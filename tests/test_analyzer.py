import shutil
import sys
import os

# Add the parent directory of tests to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)


import tempfile
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
import numpy as np
import io
import json
from src.document_analyzer.analyzer import DocumentAnalyzer, _assign_to_folders, _center_by_language, _consensus_labels, _detect_languages, _elbow_k, _file_scores, _folder_name, _keep_stems_together, _llm_folder_name, _load_model, _misc_labels, read_content, _stopwords, DEFAULT_SKIP_NAMES, MISC_FOLDER, AUTO_LANGS, EMBEDDING_MODEL, EMBEDDING_REVISION
from src.document_analyzer.organize import ORGANIZED_MARKER, organize_files, read_history, read_manifest, undo_organize
from src.document_analyzer.utils import create_weighted_text

class TestDocumentAnalyzer(unittest.TestCase):
    def setUp(self):
        # Patch where the names are looked up (analyzer.py imports them at
        # module scope), and start the patches before DocumentAnalyzer() runs
        # so every test gets the mocks instead of the real, slow-to-load model.
        model_patcher = patch('src.document_analyzer.analyzer.Embedder')
        kw_patcher = patch('src.document_analyzer.analyzer.yake.KeywordExtractor')
        mock_model_cls = model_patcher.start()
        mock_kw_cls = kw_patcher.start()
        self.addCleanup(model_patcher.stop)
        self.addCleanup(kw_patcher.stop)

        # Never append to the real ~/.local/state history from tests.
        history_dir = tempfile.TemporaryDirectory()
        self.addCleanup(history_dir.cleanup)
        self.history_path = os.path.join(history_dir.name, "history.jsonl")
        history_patcher = patch('src.document_analyzer.organize.HISTORY_PATH', self.history_path)
        history_patcher.start()
        self.addCleanup(history_patcher.stop)
        # Nor read or write the real embedding cache (a hit would also skip
        # the encode() calls these tests inspect).
        cache_patcher = patch('src.document_analyzer.analyzer.CACHE_PATH', os.path.join(history_dir.name, "cache.sqlite"))
        cache_patcher.start()
        self.addCleanup(cache_patcher.stop)

        self.analyzer = DocumentAnalyzer()
        self.mock_model = mock_model_cls.return_value
        self.mock_kw_extractor = mock_kw_cls.return_value

    def test_init(self):
        """Test that DocumentAnalyzer initializes correctly"""
        self.assertIsNotNone(self.analyzer.model)
        self.assertIsNotNone(self.analyzer.kw_extractor)

    def test_lang_auto_detects_among_common_languages(self):
        self.assertTrue(self.analyzer.auto_lang)
        self.assertEqual(list(self.analyzer.stopword_sets), AUTO_LANGS)

    def test_explicit_lang_list_restricts_detection(self):
        analyzer = DocumentAnalyzer(lang="pt, en")
        self.assertFalse(analyzer.auto_lang)
        self.assertEqual(list(analyzer.stopword_sets), ["pt", "en"])

    def test_model_loads_from_local_cache(self):
        """A cached model loads with local_files_only: no request to the Hub."""
        with patch('src.document_analyzer.analyzer.Embedder') as model_cls:
            _load_model()
        model_cls.assert_called_once_with(EMBEDDING_MODEL, EMBEDDING_REVISION, local_files_only=True)

    def test_model_downloads_only_when_not_cached(self):
        with patch('src.document_analyzer.analyzer.Embedder') as model_cls:
            model_cls.side_effect = [OSError("not in the local cache"), MagicMock()]
            _load_model()
        self.assertEqual(model_cls.call_args_list[1], ((EMBEDDING_MODEL, EMBEDDING_REVISION),))

    def test_init_rejects_low_max_clusters(self):
        """max_clusters < 3 leaves no candidate k for _find_optimal_clusters to test."""
        with self.assertRaises(ValueError):
            DocumentAnalyzer(max_clusters=2)

    def test_analyze_folder_reads_nested_files(self):
        """Regression: os.path.join(folder_path, DirEntry) used to double the path
        (DirEntry.__fspath__ already returns the full path), so any subfolder
        containing a readable file raised FileNotFoundError."""
        root = Path("test_analyze_folder_regression")
        try:
            sub = root / "sub"
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "note.txt").write_text("hello from a subfolder")

            result = self.analyzer._analyze_folder(str(sub))
            self.assertIn("note.txt", result["Content"])
            self.assertIn("hello from a subfolder", result["Content"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_analyze_folder_degrades_on_unreadable_file(self):
        """A single unreadable file inside a subfolder should not blow up the
        whole subfolder - it should degrade to filename-only, like the
        top-level scan in analyze_directory already does."""
        root = Path("test_analyze_folder_degrades")
        try:
            sub = root / "sub"
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "good.txt").write_text("fine")
            (sub / "bad.docx").write_text("not a real docx, will fail to parse")

            result = self.analyzer._analyze_folder(str(sub))
            self.assertIn("good.txt", result["Content"])
            self.assertIn("fine", result["Content"])
            self.assertIn("bad.docx", result["Content"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_analyze_directory(self):
        """Test directory analysis with mocked components"""
        # Two clusters of two: a one-file cluster would now go to Misc.
        self.mock_model.encode.return_value = np.array(
            [[0, 0], [0, 1], [10, 10], [10, 11]]
        )
        self.mock_kw_extractor.extract_keywords.return_value = [
            ('mock_keyword', 0.5)
        ]

        test_dir = Path("test_directory")

        try:
            test_dir.mkdir(exist_ok=True)
            for name in ("test1.pdf", "test2.pdf", "test3.pdf", "test4.pdf"):
                (test_dir / name).touch(exist_ok=True)

            result = self.analyzer.analyze_directory(str(test_dir))
            self.assertIsInstance(result, dict)
            # Both clusters extract the same mocked keyword, so they should
            # merge into one folder rather than one overwriting the other.
            self.assertEqual(len(result), 1)
            self.assertEqual(sum(len(files) for files in result.values()), 4)

            self.mock_model.encode.assert_called_once()
            self.assertEqual(self.mock_kw_extractor.extract_keywords.call_count, 2)
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_analyze_folder_stops_reading_once_it_has_enough_text(self):
        root = Path("test_analyze_folder_read_cap")
        try:
            root.mkdir(exist_ok=True)
            for marker in "ABC":
                (root / f"{marker}.txt").write_text(marker * 50)
            with patch('src.document_analyzer.analyzer.READ_CHARS', 60):
                content = self.analyzer._analyze_folder(str(root))["Content"]
            # Two files fill the budget; the third only adds its name.
            self.assertEqual(sum(marker * 50 in content for marker in "ABC"), 2)
            for marker in "ABC":
                self.assertIn(f"{marker}.txt", content)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_analyze_folder_skips_symlinked_directory_cycle(self):
        """Regression: a symlinked directory pointing back at an ancestor used
        to recurse forever (entry.is_dir() follows symlinks by default)."""
        root = Path("test_analyze_folder_symlink_cycle")
        try:
            root.mkdir(exist_ok=True)
            (root / "note.txt").write_text("hello")
            loop = root / "loop"
            # Absolute target: a relative one resolves from inside root and
            # dangles, which never formed a cycle at all.
            try:
                loop.symlink_to(root.resolve(), target_is_directory=True)
            except OSError:  # Windows without symlink privileges
                self.skipTest("creating symlinks isn't permitted here")
            self.assertTrue(loop.resolve() == root.resolve())

            result = self.analyzer._analyze_folder(str(root))
            self.assertIn("note.txt", result["Content"])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_analyze_directory_skips_previously_organized_folder(self):
        """A folder bearing organize_files' marker file is this tool's own
        prior output - it should be skipped, not re-clustered as a document."""
        self.mock_model.encode.return_value = np.array([[0, 0], [1, 1], [2, 2]])
        self.mock_kw_extractor.extract_keywords.return_value = [('mock_keyword', 0.5)]

        test_dir = Path("test_directory_marker")
        try:
            test_dir.mkdir(exist_ok=True)
            for name in ("test1.pdf", "test2.pdf", "test3.pdf"):
                (test_dir / name).touch(exist_ok=True)

            organized = test_dir / "Cluster_old"
            organized.mkdir()
            (organized / ORGANIZED_MARKER).touch()
            (organized / "leftover.txt").write_text("should not be read")

            self.analyzer.analyze_directory(str(test_dir))

            encoded_texts = self.mock_model.encode.call_args[0][0]
            self.assertEqual(len(encoded_texts), 3)
            self.assertFalse(any("leftover" in t for t in encoded_texts))
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_analyze_directory_skips_hidden_and_noise_entries_by_default(self):
        """Dotfiles/dotdirs and known noise dirs (__pycache__, node_modules)
        shouldn't be embedded and clustered as if they were real documents."""
        self.mock_model.encode.return_value = np.array([[0, 0], [1, 1], [2, 2]])
        self.mock_kw_extractor.extract_keywords.return_value = [('mock_keyword', 0.5)]

        test_dir = Path("test_directory_noise")
        try:
            test_dir.mkdir(exist_ok=True)
            for name in ("test1.pdf", "test2.pdf", "test3.pdf"):
                (test_dir / name).touch(exist_ok=True)

            (test_dir / ".hidden.txt").write_text("dotfile, should be skipped")
            (test_dir / ".git").mkdir()
            (test_dir / ".git" / "config").write_text("git internals")
            for noise_name in DEFAULT_SKIP_NAMES:
                noise_dir = test_dir / noise_name
                noise_dir.mkdir()
                (noise_dir / "junk.txt").write_text("noise")

            self.analyzer.analyze_directory(str(test_dir))

            encoded_texts = self.mock_model.encode.call_args[0][0]
            self.assertEqual(len(encoded_texts), 3)
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_analyze_directory_include_all_disables_noise_filtering(self):
        """skip_noise=False (--include-all) should process hidden entries too."""
        self.mock_model.encode.return_value = np.array([[0, 0], [1, 1]])
        self.mock_kw_extractor.extract_keywords.return_value = [('mock_keyword', 0.5)]

        analyzer = DocumentAnalyzer(skip_noise=False)

        test_dir = Path("test_directory_noise_included")
        try:
            test_dir.mkdir(exist_ok=True)
            (test_dir / "test1.pdf").touch()
            (test_dir / ".hidden.txt").write_text("dotfile")

            analyzer.analyze_directory(str(test_dir))

            encoded_texts = self.mock_model.encode.call_args[0][0]
            self.assertEqual(len(encoded_texts), 2)
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_analyze_directory_exclude_pattern_applies_regardless_of_skip_noise(self):
        """--exclude patterns are an explicit user ask, so they should still
        apply even with skip_noise=False (--include-all)."""
        self.mock_model.encode.return_value = np.array([[0, 0], [1, 1]])
        self.mock_kw_extractor.extract_keywords.return_value = [('mock_keyword', 0.5)]

        analyzer = DocumentAnalyzer(skip_noise=False, exclude_patterns=["*.log"])

        test_dir = Path("test_directory_exclude")
        try:
            test_dir.mkdir(exist_ok=True)
            (test_dir / "test1.pdf").touch()
            (test_dir / "test2.pdf").touch()
            (test_dir / "debug.log").write_text("noisy log output")

            analyzer.analyze_directory(str(test_dir))

            encoded_texts = self.mock_model.encode.call_args[0][0]
            self.assertEqual(len(encoded_texts), 2)
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_analyze_directory_with_exceptions(self):
        """Test directory analysis raises for a missing directory"""
        with self.assertRaises(FileNotFoundError):
            self.analyzer.analyze_directory("nonexistent_directory")

    def test_find_optimal_clusters(self):
        """Test optimal cluster detection"""
        # Create sample embeddings
        embeddings = np.random.rand(100, 10).astype('float32')

        optimal_k = self.analyzer._find_optimal_clusters(embeddings)
        self.assertGreater(optimal_k, 1)
        # max_k default is 10, inclusive since the off-by-one fix - k=10 is
        # now a legitimately reachable candidate, not just k<10.
        self.assertLessEqual(optimal_k, 10)

    def test_find_optimal_clusters_small_input(self):
        """Regression: 2-4 embeddings used to crash (elbow method needs >=3
        k-candidates, i.e. >=5 documents, for a non-empty 2nd derivative)."""
        for n in (1, 2, 3, 4, 5):
            embeddings = np.random.rand(n, 10).astype('float32')
            optimal_k = self.analyzer._find_optimal_clusters(embeddings)
            self.assertGreaterEqual(optimal_k, 1)
            self.assertLess(optimal_k, n if n > 1 else 2)

    def test_find_optimal_clusters_reaches_configured_max(self):
        """Regression: K = range(2, min(n, max_k)) excluded max_k itself, so
        --max-clusters never tested its own value. With 4 well-separated,
        tight true clusters and max_k=4, k=4 must be reachable and win."""
        rng = np.random.default_rng(0)
        centers = [(0, 0), (1000, 1000), (2000, 2000), (3000, 3000)]
        embeddings = np.vstack([
            rng.normal(loc=center, scale=0.1, size=(5, 2)) for center in centers
        ])

        optimal_k = self.analyzer._find_optimal_clusters(embeddings, max_k=4)
        self.assertEqual(optimal_k, 4)

    def test_silhouette_decides_against_two_low_votes(self):
        """Regression: k was the median of three votes, so Davies-Bouldin
        (2) and elbow (3) outvoted silhouette (10) on 134 real PDFs."""
        embeddings = np.random.default_rng(0).random((30, 4))
        rising = iter(range(100))  # silhouette best at the last k
        with patch("src.document_analyzer.analyzer.silhouette_score", side_effect=lambda *a, **kw: next(rising)), \
             patch("src.document_analyzer.analyzer.davies_bouldin_score", side_effect=lambda e, labels: labels.max()):
            k = self.analyzer._find_optimal_clusters(embeddings, max_k=6)
        self.assertEqual(self.analyzer.k_scores["votes"]["davies_bouldin"], 2)
        self.assertEqual(k, 6)

    def test_elbow_votes_for_sharpest_bend(self):
        """Regression: K[argmin(2nd diff)] picked the flattest stretch and was
        off by one; the elbow is the max 2nd difference, centred on K[i+1].
        Here inertia barely drops 2->3, collapses 3->4, then flattens: k=4.
        The old formula returned 2 for this curve."""
        self.assertEqual(_elbow_k(range(2, 7), [100, 90, 20, 18, 17]), 4)

    def test_elbow_needs_three_points(self):
        self.assertIsNone(_elbow_k(range(2, 4), [100, 50]))

    def test_find_optimal_clusters_records_scores_for_report(self):
        rng = np.random.default_rng(0)
        embeddings = rng.random((12, 3))
        k = self.analyzer._find_optimal_clusters(embeddings, max_k=5)

        scores = self.analyzer.k_scores
        self.assertEqual(scores["k"], [2, 3, 4, 5])
        self.assertEqual(scores["chosen"], k)
        for metric in ("inertia", "silhouette", "davies_bouldin"):
            self.assertEqual(len(scores[metric]), 4)
        self.assertEqual(set(scores["votes"]), {"silhouette", "davies_bouldin", "elbow"})

    def test_far_document_goes_to_misc(self):
        """KMeans glues a one-off to its nearest cluster; one far from its
        centroid (> mean + 2 std) should land in Misc instead."""
        rng = np.random.default_rng(0)
        groups = [rng.normal(loc=c, scale=0.01, size=(5, 2)) for c in ((0, 0), (100, 0), (0, 100))]
        outlier = np.array([[6.0, 0.0]])  # nearest to group (0, 0), but well outside it
        self.mock_model.encode.return_value = np.vstack(groups + [outlier])
        self.mock_kw_extractor.extract_keywords.return_value = [("topic", 0.5)]

        test_dir = Path("test_misc_directory")
        try:
            test_dir.mkdir(exist_ok=True)
            for i in range(16):
                (test_dir / f"doc{i:02d}.txt").write_text("x")
            with patch.object(self.analyzer, "_find_optimal_clusters", return_value=3):
                result = self.analyzer.analyze_directory(str(test_dir))

            # scandir order is arbitrary; last_run["paths"] says which file
            # got the outlier's embedding (the 16th encode() row).
            self.assertEqual(result[MISC_FOLDER], [self.analyzer.last_run["paths"][15]])
            # Misc gets no keyword extraction: only the 3 real clusters do.
            self.assertEqual(self.mock_kw_extractor.extract_keywords.call_count, 3)
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_misc_takes_documents_closer_to_another_cluster(self):
        """Negative silhouette: on average nearer the other cluster's
        members than its own, so it belongs to neither."""
        emb = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10], [6, 6]], dtype=float)
        labels = np.array([0, 0, 0, 1, 1, 1, 0])  # [6, 6] glued to cluster 0
        centers = np.array([emb[labels == c].mean(axis=0) for c in (0, 1)])
        result = _misc_labels(emb, labels, centers, z=100)  # distance rule out of play
        self.assertEqual(result.tolist(), [0, 0, 0, 1, 1, 1, -1])

    def test_consensus_keeps_together_what_the_kmeans_runs_keep_together(self):
        rng = np.random.default_rng(0)
        emb = np.vstack([rng.normal(loc=c, scale=0.5, size=(8, 2)) for c in ((0, 0), (6, 0), (0, 6))])
        labels = _consensus_labels(emb, 3)
        self.assertEqual([len(set(labels[i:i + 8].tolist())) for i in (0, 8, 16)], [1, 1, 1])
        self.assertEqual(len(set(labels.tolist())), 3)
        self.assertEqual(labels.tolist(), _consensus_labels(emb, 3).tolist())  # fixed seeds

    def test_misc_takes_a_document_left_alone_in_its_cluster(self):
        emb = np.array([[0, 0], [0, 1], [10, 10]], dtype=float)
        labels = np.array([0, 0, 1])
        centers = np.array([[0, 0.5], [10, 10]])
        self.assertEqual(_misc_labels(emb, labels, centers, z=100).tolist(), [0, 0, -1])

    def _analyze_docs(self, name, count, **kwargs):
        """analyze_directory on `count` one-line .txt files in a scratch dir."""
        test_dir = Path(name)
        try:
            test_dir.mkdir(exist_ok=True)
            for i in range(count):
                (test_dir / f"doc{i:02d}.txt").write_text("x")
            return self.analyzer.analyze_directory(str(test_dir), **kwargs)
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_a_folder_count_is_used_as_is_with_no_misc(self):
        """3 obvious groups and an outlier, 2 folders asked: exactly 2."""
        rng = np.random.default_rng(0)
        groups = [rng.normal(loc=c, scale=0.01, size=(5, 2)) for c in ((0, 0), (100, 0), (0, 100))]
        self.mock_model.encode.return_value = np.vstack(groups + [np.array([[6.0, 0.0]])])
        self.mock_kw_extractor.extract_keywords.side_effect = [[("alpha", 0.5)], [("beta", 0.5)]]
        with patch.object(self.analyzer, "_find_optimal_clusters") as pick:
            result = self._analyze_docs("test_n_folders_directory", 16, folders=2)
        pick.assert_not_called()
        self.assertEqual(sorted(result), ["Alpha", "Beta"])
        with self.assertRaises(ValueError):
            self._analyze_docs("test_n_folders_directory", 2, folders=0)

    def test_folder_names_name_one_cluster_each(self):
        docs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
        names = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.mock_model.encode.side_effect = [docs, names]  # the documents, then the names
        result = self._analyze_docs("test_folder_names_directory", 4, folders=["Alpha", "Beta"])
        paths = self.analyzer.last_run["paths"]
        self.assertEqual({k: sorted(v) for k, v in result.items()}, {"Alpha": sorted(paths[:2]), "Beta": sorted(paths[2:])})
        self.mock_kw_extractor.extract_keywords.assert_not_called()  # the user named them

    def test_spaced_names(self):
        ring = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
        self.mock_model.encode.return_value = np.vstack([ring, ring + 100])
        self.mock_kw_extractor.extract_keywords.side_effect = [[("alpha beta", 0.5)], [("gamma delta", 0.5)]]
        self.analyzer.spaced_names = True
        with patch.object(self.analyzer, "_find_optimal_clusters", return_value=2):
            result = self._analyze_docs("test_spaced_names_directory", 10)
        self.assertEqual(sorted(result), ["Alpha beta", "Gamma delta"])

    def test_split_folder(self):
        files = [f"f{i}.txt" for i in range(8)]
        ring = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
        self.analyzer.last_run = {
            "paths": files + ["other.txt"],
            "texts": [f"text {i}" for i in range(9)],
            "embeddings": np.vstack([ring, ring + 100, [[50.0, 50.0]]]),
        }
        self.mock_kw_extractor.extract_keywords.side_effect = [[("alpha", 0.5)], [("beta", 0.5)]]
        with patch.object(self.analyzer, "_find_optimal_clusters", return_value=2):
            folders, scores = self.analyzer.split_folder("Parent", files)
        self.assertEqual(sorted(folders), ["Parent/Alpha", "Parent/Beta"])
        self.assertEqual(sorted(sum(folders.values(), [])), files)
        self.assertEqual(sorted(scores), files)
        with self.assertRaises(ValueError):
            self.analyzer.split_folder("Parent", files[:3])

    def test_min_files_sends_small_clusters_to_misc(self):
        emb = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10], [20, 0], [20, 1]], dtype=float)
        labels = np.array([0, 0, 0, 1, 1, 1, 2, 2])
        centers = np.array([emb[labels == c].mean(axis=0) for c in (0, 1, 2)])
        self.assertEqual(_misc_labels(emb, labels, centers, z=100).tolist(), labels.tolist())
        self.assertEqual(_misc_labels(emb, labels, centers, z=100, min_files=3).tolist(), [0, 0, 0, 1, 1, 1, -1, -1])

    def test_files_sharing_a_name_stay_together(self):
        folders = {"A": ["r.pdf", "x.txt"], "B": ["r.docx", "r.md"], MISC_FOLDER: ["s.txt"], "C": ["s.pdf", "q.txt"], "D": ["q.md"]}
        self.assertEqual(_keep_stems_together(folders), {
            "A": ["x.txt"],
            "B": ["r.pdf", "r.docx", "r.md"],  # 2 of the 3 were there
            "C": ["s.txt", "s.pdf", "q.txt", "q.md"],  # ties: not Misc, then the first
        })

    def test_misc_threshold_zero_disables_misc(self):
        self.analyzer.misc_threshold = 0
        rng = np.random.default_rng(0)
        groups = [rng.normal(loc=c, scale=0.01, size=(5, 2)) for c in ((0, 0), (100, 0), (0, 100))]
        self.mock_model.encode.return_value = np.vstack(groups + [np.array([[6.0, 0.0]])])
        self.mock_kw_extractor.extract_keywords.return_value = [("topic", 0.5)]

        test_dir = Path("test_misc_disabled_directory")
        try:
            test_dir.mkdir(exist_ok=True)
            for i in range(16):
                (test_dir / f"doc{i:02d}.txt").write_text("x")
            with patch.object(self.analyzer, "_find_optimal_clusters", return_value=3):
                result = self.analyzer.analyze_directory(str(test_dir))
            self.assertNotIn(MISC_FOLDER, result)
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_organize_clusters(self):
        """Test cluster organization"""
        result = self.analyzer._organize_clusters(['doc', 'doc', 'doc'], ['doc1', 'doc2', 'doc3'], [0, 0, 1])
        self.assertIsInstance(result, dict)
        self.assertEqual(len(result), 2)  # Should have 2 clusters
        
    def test_extract_keywords(self):
        """Test keyword extraction"""
        self.mock_kw_extractor.extract_keywords.return_value = [
            ('keyword1', 0.5),
            ('keyword2', 0.3)
        ]

        text_list = ['This is a test document', 'Another test']
        keywords = self.analyzer._extract_keywords(text_list)

        self.assertEqual(keywords, ['keyword1', 'keyword2'])
        
    def test_create_weighted_text(self):
        """Test weighted text creation"""
        path = "test.pdf"
        content = "Test content"

        weighted_text = create_weighted_text(path, content)
        self.assertIn("test", weighted_text)
        self.assertIn(content, weighted_text)

    def test_create_weighted_text_separates_repetitions(self):
        """Repeated filenames must be space-separated, not glued together."""
        self.assertEqual(
            create_weighted_text("a.pdf", None, path_weight=3),
            "a a a",
        )

    def test_create_weighted_text_uses_name_words_without_extension(self):
        """Separators become spaces and the extension is dropped, so YAKE
        can't put 'feijoada.txt' into a folder name."""
        self.assertEqual(
            create_weighted_text("receita_pão-de.queijo.txt", None, path_weight=1),
            "receita pão de queijo",
        )

    def test_folder_name_drops_words_shared_between_keywords(self):
        """Overlapping YAKE keywords shouldn't repeat words in the folder name."""
        self.assertEqual(
            _folder_name(["engenharia eletrica", "energia eletrica", "ignored"]),
            "Engenharia_eletrica_energia",
        )
        self.assertEqual(_folder_name(["contrato", "imobiliario"]), "Contrato_imobiliario")
        self.assertEqual(_folder_name([]), "")
        # the same word with and without accents (file name vs. text)
        self.assertEqual(_folder_name(["circuitos eletricos", "elétricos resposta"]), "Circuitos_eletricos_resposta")

    def test_organize_files_moves_files_in_place(self):
        """organize_files should move each listed file into its cluster folder."""
        source_dir = Path("test_organize_source")
        try:
            source_dir.mkdir(exist_ok=True)
            (source_dir / "a.txt").write_text("a")
            (source_dir / "b.txt").write_text("b")

            organize_files(
                {"Cluster_one": ["a.txt", "b.txt"]}, str(source_dir)
            )

            dest_dir = source_dir / "Cluster_one"
            self.assertTrue((dest_dir / "a.txt").exists())
            self.assertTrue((dest_dir / "b.txt").exists())
            self.assertFalse((source_dir / "a.txt").exists())
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_organize_files_target_dir(self):
        """organize_files should support moving into a separate target directory."""
        source_dir = Path("test_organize_source2")
        target_dir = Path("test_organize_target2")
        try:
            source_dir.mkdir(exist_ok=True)
            (source_dir / "a.txt").write_text("a")

            organize_files(
                {"Cluster_one": ["a.txt"]}, str(source_dir), str(target_dir)
            )

            self.assertTrue((target_dir / "Cluster_one" / "a.txt").exists())
            self.assertFalse((source_dir / "a.txt").exists())
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)
            shutil.rmtree(target_dir, ignore_errors=True)

    def test_organize_files_missing_source_skipped(self):
        """A file listed in folder_structure but absent on disk should be skipped, not raise."""
        source_dir = Path("test_organize_source3")
        try:
            source_dir.mkdir(exist_ok=True)
            # No files created - "missing.txt" doesn't exist on disk.
            result = organize_files(
                {"Cluster_one": ["missing.txt"]}, str(source_dir)
            )
            self.assertFalse((source_dir / "Cluster_one" / "missing.txt").exists())
            self.assertIsNone(result)  # nothing moved -> no manifest written
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_organize_files_skips_existing_destination(self):
        """shutil.move -> os.rename on POSIX silently clobbers an existing
        destination; organize_files must check first and skip instead."""
        source_dir = Path("test_organize_overwrite_source")
        try:
            source_dir.mkdir(exist_ok=True)
            (source_dir / "a.txt").write_text("new content")

            dest_dir = source_dir / "Cluster_one"
            dest_dir.mkdir()
            (dest_dir / "a.txt").write_text("original content")

            organize_files({"Cluster_one": ["a.txt"]}, str(source_dir))

            self.assertEqual((dest_dir / "a.txt").read_text(), "original content")
            self.assertTrue((source_dir / "a.txt").exists())
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_organize_files_writes_manifest_and_undo_restores(self):
        """organize_files should record moves in a manifest that undo_organize
        can replay in reverse."""
        source_dir = Path("test_organize_manifest_source")
        try:
            source_dir.mkdir(exist_ok=True)
            (source_dir / "a.txt").write_text("a")

            manifest_path = organize_files(
                {"Cluster_one": ["a.txt"]}, str(source_dir)
            )

            self.assertIsNotNone(manifest_path)
            self.assertTrue(os.path.exists(manifest_path))

            dest_file = source_dir / "Cluster_one" / "a.txt"
            self.assertTrue(dest_file.exists())
            self.assertFalse((source_dir / "a.txt").exists())

            undo_organize(manifest_path)

            self.assertTrue((source_dir / "a.txt").exists())
            self.assertFalse(dest_file.exists())
            # Nothing left behind: the emptied cluster folder (marker and
            # all) and the fully-replayed manifest are both removed.
            self.assertFalse((source_dir / "Cluster_one").exists())
            self.assertFalse(os.path.exists(manifest_path))
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_organize_files_records_history_newest_first(self):
        source_dir = Path("test_history_source")
        try:
            source_dir.mkdir(exist_ok=True)
            for name in ("a.txt", "b.txt"):
                (source_dir / name).write_text(name)
            first = organize_files({"One": ["a.txt"]}, str(source_dir))
            with open(self.history_path, "a") as f:
                f.write("not json\n")  # a corrupt line must not break --history
            second = organize_files({"Two": ["b.txt"]}, str(source_dir), copy=True)

            entries = read_history()
            self.assertEqual([e["manifest"] for e in entries],
                             [os.path.abspath(second), os.path.abspath(first)])
            self.assertEqual((entries[0]["files"], entries[0]["copy"]), (1, True))
            self.assertEqual(entries[1]["source_dir"], os.path.abspath(source_dir))
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_undo_keeps_manifest_and_folder_when_an_entry_is_skipped(self):
        source_dir = Path("test_undo_partial_source")
        try:
            source_dir.mkdir(exist_ok=True)
            (source_dir / "a.txt").write_text("a")
            (source_dir / "b.txt").write_text("b")
            manifest_path = organize_files(
                {"Cluster_one": ["a.txt", "b.txt"]}, str(source_dir)
            )
            # Someone recreated a.txt at its original spot: that restore must
            # be skipped, so the folder still holds a file and the manifest stays.
            (source_dir / "a.txt").write_text("new a")

            undo_organize(manifest_path)

            self.assertEqual((source_dir / "a.txt").read_text(), "new a")
            self.assertTrue((source_dir / "b.txt").exists())
            self.assertTrue((source_dir / "Cluster_one" / "a.txt").exists())
            self.assertTrue(os.path.exists(manifest_path))
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_copy_keeps_originals_and_undo_removes_only_copies(self):
        source_dir = Path("test_copy_source")
        try:
            source_dir.mkdir(exist_ok=True)
            (source_dir / "a.txt").write_text("a")
            (source_dir / "sub").mkdir()
            (source_dir / "sub" / "inner.txt").write_text("inner")

            manifest_path = organize_files(
                {"Cluster_one": ["a.txt", "sub"]}, str(source_dir), copy=True
            )

            # Originals untouched, copies (file and whole subfolder) in place.
            self.assertTrue((source_dir / "a.txt").exists())
            self.assertTrue((source_dir / "sub" / "inner.txt").exists())
            self.assertEqual((source_dir / "Cluster_one" / "a.txt").read_text(), "a")
            self.assertEqual((source_dir / "Cluster_one" / "sub" / "inner.txt").read_text(), "inner")

            undo_organize(manifest_path)

            self.assertTrue((source_dir / "a.txt").exists())
            self.assertTrue((source_dir / "sub" / "inner.txt").exists())
            self.assertFalse((source_dir / "Cluster_one").exists())
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_undo_never_deletes_a_copy_whose_original_is_gone(self):
        source_dir = Path("test_copy_orphan_source")
        try:
            source_dir.mkdir(exist_ok=True)
            (source_dir / "a.txt").write_text("a")
            manifest_path = organize_files(
                {"Cluster_one": ["a.txt"]}, str(source_dir), copy=True
            )
            (source_dir / "a.txt").unlink()  # the copy is now the only one

            undo_organize(manifest_path)

            self.assertTrue((source_dir / "Cluster_one" / "a.txt").exists())
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_undo_keeps_a_copy_that_was_edited(self):
        source_dir = Path("test_copy_edited_source")
        try:
            source_dir.mkdir(exist_ok=True)
            for name in ("a.txt", "b.txt"):
                (source_dir / name).write_text(name)
            (source_dir / "sub").mkdir()
            (source_dir / "sub" / "inner.txt").write_text("inner")
            manifest_path = organize_files(
                {"Cluster_one": ["a.txt", "b.txt", "sub"]}, str(source_dir), copy=True
            )
            copies = source_dir / "Cluster_one"
            (copies / "a.txt").write_text("edited a")
            (copies / "sub" / "inner.txt").write_text("edited inner")

            self.assertEqual(undo_organize(manifest_path), (3, 2))

            self.assertEqual((copies / "a.txt").read_text(), "edited a")
            self.assertEqual((copies / "sub" / "inner.txt").read_text(), "edited inner")
            self.assertFalse((copies / "b.txt").exists())  # untouched: removed
            self.assertTrue(os.path.exists(manifest_path))
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_interrupted_run_still_writes_manifest(self):
        """Ctrl-C mid-run (not an Exception, so not caught per file): the
        files already moved must still be in a manifest undo can replay.
        And already on disk before the run ends - what a SIGKILL, which
        skips every finally, would leave."""
        source_dir = Path("test_interrupted_source")
        real_move = shutil.move
        calls, on_disk = [], []

        def move_then_interrupt(src, dst):
            calls.append(src)
            if len(calls) > 1:
                on_disk.extend(read_manifest(str(m)) for m in source_dir.glob(".file_organizer_manifest_*.json"))
                raise KeyboardInterrupt
            return real_move(src, dst)

        try:
            source_dir.mkdir(exist_ok=True)
            for name in ("a.txt", "b.txt"):
                (source_dir / name).write_text(name)
            with patch("src.document_analyzer.organize.shutil.move", side_effect=move_then_interrupt), \
                    self.assertRaises(KeyboardInterrupt):
                organize_files({"Cluster_one": ["a.txt", "b.txt"]}, str(source_dir))

            self.assertEqual([len(m) for m in on_disk], [1])
            manifests = list(source_dir.glob(".file_organizer_manifest_*.json"))
            self.assertEqual(len(manifests), 1)
            self.assertEqual(len(read_manifest(str(manifests[0]))), 1)
            self.assertEqual([e["files"] for e in read_history()], [1])  # its two lines, one run
            undo_organize(str(manifests[0]))
            self.assertEqual((source_dir / "a.txt").read_text(), "a.txt")
            self.assertTrue((source_dir / "b.txt").exists())
            self.assertFalse((source_dir / "Cluster_one").exists())
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

    def test_undo_reads_an_old_json_list_manifest(self):
        """Manifests written before they were appended line by line were one
        JSON list; those runs must stay undoable."""
        source_dir = Path("test_old_manifest_source")
        try:
            (source_dir / "Cluster_one").mkdir(parents=True)
            (source_dir / "Cluster_one" / "a.txt").write_text("a")
            manifest = source_dir / ".file_organizer_manifest_20261101-120000.json"
            manifest.write_text(json.dumps([{"source": str(source_dir / "a.txt"),
                                             "destination": str(source_dir / "Cluster_one" / "a.txt")}], indent=2))

            self.assertEqual(undo_organize(str(manifest)), (1, 0))
            self.assertEqual((source_dir / "a.txt").read_text(), "a")
        finally:
            shutil.rmtree(source_dir, ignore_errors=True)

class TestRoadmapFeatures(unittest.TestCase):
    """Cache, --into, scores, hierarchy, local-LLM names, OCR and sensitive
    flags, with TestDocumentAnalyzer's setUp (mocked model, temp cache and
    history)."""

    def setUp(self):
        TestDocumentAnalyzer.setUp(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _encode_by_name(self, vectors):
        """encode() side effect: each text gets the vector of the first key
        (longest first) found in it."""
        keys = sorted(vectors, key=len, reverse=True)
        def encode(texts, **kwargs):
            return np.array([next(vectors[k] for k in keys if k in t) for t in texts], dtype=float)
        self.mock_model.encode.side_effect = encode

    def _files(self, folder, *names):
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            (folder / name).write_text("")
        return folder

    def test_second_run_reads_embeddings_from_cache(self):
        src = self._files(self.root / "src", "a.txt", "b.txt", "c.txt")
        self.mock_model.encode.return_value = np.eye(3)
        self.mock_kw_extractor.extract_keywords.return_value = [("topic", 0.5)]
        first = self.analyzer.analyze_directory(str(src))
        second = self.analyzer.analyze_directory(str(src))
        self.mock_model.encode.assert_called_once()
        self.assertEqual(first, second)

    def test_pdf_text_is_read_once_per_content(self):
        """The text cache: an unchanged PDF isn't parsed again, a changed one
        is; other formats are always read, and so is everything with
        use_cache=False."""
        src = self.root / "src"
        src.mkdir()
        for name in ("a.pdf", "b.pdf", "c.txt"):
            (src / name).write_bytes(name.encode())
        self.mock_model.encode.side_effect = lambda texts, **kw: np.random.default_rng(len(texts)).random((len(texts), 4))
        self.mock_kw_extractor.extract_keywords.return_value = [("topic", 0.5)]
        with patch("src.document_analyzer.analyzer.read_file", return_value="some text") as read:
            for expected in (3, 4):  # 2 PDFs + c.txt, then c.txt only
                self.analyzer.analyze_directory(str(src))
                self.assertEqual(read.call_count, expected)
            (src / "a.pdf").write_bytes(b"changed")
            self.analyzer.analyze_directory(str(src))
            self.assertEqual(read.call_count, 6)  # a.pdf + c.txt
            self.analyzer.use_cache = False
            self.analyzer.analyze_directory(str(src))
            self.assertEqual(read.call_count, 9)

    def test_speech_is_transcribed_once_per_file(self):
        """Audio and video go through the text cache too: transcribing is the
        slowest reader."""
        src = self.root / "src"
        src.mkdir()
        (src / "talk.webm").write_bytes(b"\x1aE\xdf\xa3" * 1000)
        (src / "notes.txt").write_text("notes")
        self.mock_model.encode.side_effect = lambda texts, **kw: np.random.default_rng(len(texts)).random((len(texts), 4))
        self.mock_kw_extractor.extract_keywords.return_value = [("topic", 0.5)]
        with patch("src.document_analyzer.analyzer.read_audio_metadata", return_value="spoken words") as speech:
            self.analyzer.analyze_directory(str(src))
            self.analyzer.analyze_directory(str(src))
        speech.assert_called_once()

    @unittest.skipIf(os.name == "nt", "POSIX permissions")
    def test_cache_file_is_private(self):
        from src.document_analyzer import analyzer as analyzer_module
        db = analyzer_module._open_cache()
        db.close()
        self.assertEqual(os.stat(analyzer_module.CACHE_PATH).st_mode & 0o777, 0o600)

    def test_into_files_documents_into_existing_folders(self):
        archive = self.root / "archive"
        self._files(archive / "Alpha", "a1.txt", "a2.txt")
        self._files(archive / "Beta", "b1.txt", "b2.txt")
        src = self._files(self.root / "src", "new_alpha.txt", "zeta.txt")
        self._encode_by_name({"a1": [1, 0.1], "a2": [1, -0.1], "b1": [0.1, 1], "b2": [-0.1, 1],
                              "new alpha": [1, 0.05], "zeta": [-1, -1]})

        folders = self.analyzer.analyze_directory(str(src), into=str(archive))

        # Close to Alpha's files -> Alpha. Far from everything, and too
        # few strays for a new folder -> Misc.
        self.assertEqual(folders, {"Alpha": ["new_alpha.txt"], MISC_FOLDER: ["zeta.txt"]})
        self.assertEqual(self.analyzer.last_run["scores"]["new_alpha.txt"], 1.0)  # scored against Alpha's prototype

        organize_files(folders, str(src), str(archive))
        self.assertTrue((archive / "Alpha" / "new_alpha.txt").exists())
        # The user's folder must not be marked as the tool's (a later run
        # would skip it); the folder the tool created is.
        self.assertFalse((archive / "Alpha" / ORGANIZED_MARKER).exists())
        self.assertTrue((archive / MISC_FOLDER / ORGANIZED_MARKER).exists())

    def test_into_measures_a_folders_spread_without_each_file(self):
        """With each archive file in its folder's mean, a 3-file folder looked
        2/3 as spread, and a new file as close to it as its files are to each
        other was refused."""
        def at(*degrees):
            return np.array([[np.cos(np.radians(d)), np.sin(np.radians(d))] for d in degrees])
        archive = at(-10, 0, 10, 80, 90, 100)
        fits, _ = _assign_to_folders(at(20, 45), archive, ["A"] * 3 + ["B"] * 3, 2.0)
        self.assertEqual(fits, ["A", None])  # 45 degrees: halfway, fits neither
        lonely, _ = _assign_to_folders(at(5), at(0, 90), ["A", "B"], 2.0)
        self.assertEqual(lonely, [None])  # 1-file folders show no spread: nothing fits

    def test_into_never_treats_its_own_folders_as_documents(self):
        """`organize-files ~/Docs --into ~/Docs`: sort the loose files into
        the subfolders next to them, without clustering those subfolders."""
        root = self._files(self.root / "docs", "new_alpha.txt")
        self._files(root / "Alpha", "a1.txt", "a2.txt")
        self._encode_by_name({"a1": [1, 0.1], "a2": [1, -0.1], "new alpha": [1, 0.0]})
        self.assertEqual(self.analyzer.analyze_directory(str(root), into=str(root)), {"Alpha": ["new_alpha.txt"]})

    def test_file_scores_are_cosine_to_folder_centroid(self):
        emb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        scores = _file_scores(["a", "b", "c"], emb, {"X": ["a", "b"], "Y": ["c"]})
        self.assertEqual(scores, {"a": 0.71, "b": 0.71, "c": 1.0})

    def test_depth_two_splits_big_clusters_into_subfolders(self):
        files = [f"f{i:02d}.txt" for i in range(22)]
        sub_labels = np.array([0] * 10 + [1] * 9 + [-1])
        # The first child has no words but its parent's: the parent was named
        # after it, so its files stay in "Space" (not "Space/Cluster_0").
        self.mock_kw_extractor.extract_keywords.side_effect = [
            [("space", 0.1)], [("space", 0.1)], [("stars", 0.1)], [("other", 0.1)],
        ]

        def cluster(embeddings, **kwargs):
            self.analyzer.k_scores = {"silhouette": [0.3]}  # clearer than the level above's 0.2
            return sub_labels
        with patch.object(self.analyzer, "_cluster", side_effect=cluster):
            result = self.analyzer._organize_clusters(files, files, [0] * 20 + [1] * 2, np.zeros((22, 2)),
                                                      depth=2, silhouette=0.2)

        self.assertEqual({k: len(v) for k, v in result.items()}, {"Space": 11, "Space/Stars": 9, "Other": 2})

    def test_a_folder_splits_only_where_its_split_is_as_clear_as_the_level_above(self):
        """Two tight groups make subfolders; one round blob, however big,
        stays one folder (its best split is far less clear)."""
        rng = np.random.default_rng(0)
        pair = np.vstack([rng.normal((0, 0), 0.3, (12, 2)), rng.normal((0, 4), 0.3, (12, 2))])
        blob = rng.normal((10, 2), 1.0, (24, 2))
        files = [f"a{i:02d}" for i in range(12)] + [f"b{i:02d}" for i in range(12)] + [f"c{i:02d}" for i in range(24)]

        def name(files, *args):
            return "".join(sorted({f[0] for f in files}))
        with patch.object(self.analyzer, "_cluster_name", side_effect=name):
            result = self.analyzer._organize_clusters(files, files, [0] * 24 + [1] * 24, np.vstack([pair, blob]),
                                                      depth=3, silhouette=0.6)

        self.assertEqual(sorted(k for k in result if "/" in k), ["ab/a", "ab/b"])
        self.assertEqual(len(result["c"]), 24)

    def test_a_mixed_top_level_folder_hands_its_subfolders_up(self):
        """Three tight clusters and one far less coherent (two groups 90
        degrees apart): its split goes to the top level, its leftover to
        Misc - not "de/d", "de/e" and "de"."""
        rng = np.random.default_rng(0)
        emb = np.vstack([rng.normal(centre, 0.1, (6, 2)) for centre in ((10, 0), (0, 10), (-10, 0))]
                        + [rng.normal((7, -7), 0.1, (6, 2)), rng.normal((-7, -7), 0.1, (6, 2)), [[0, -10]]])
        files = [f"{letter}{i}" for letter in "abcde" for i in range(6)] + ["x"]

        def cluster(embeddings, **kwargs):  # only the 13-file cluster is big enough to try
            self.analyzer.k_scores = {"silhouette": [0.9]}
            return np.array([0] * 6 + [1] * 6 + [-1])

        def name(files, *args):
            return "".join(sorted({f[0] for f in files}))
        with patch.object(self.analyzer, "_cluster", side_effect=cluster), \
                patch.object(self.analyzer, "_cluster_name", side_effect=name):
            result = self.analyzer._organize_clusters(files, files, [0] * 6 + [1] * 6 + [2] * 6 + [3] * 13, emb,
                                                      depth=2, silhouette=0.6)

        self.assertEqual({k: len(v) for k, v in result.items()}, {"a": 6, "b": 6, "c": 6, "d": 6, "e": 6, MISC_FOLDER: 1})

    def test_keywords_far_from_the_cluster_centre_dont_name_it(self):
        # A signature's name tops YAKE's list but carries no topic.
        vectors = {"amadeu paz adriano": [0.0, 1.0], "seguro vida": [1.0, 0.0], "apolice": [0.9, 0.1]}
        self.mock_model.encode.side_effect = lambda texts: np.array([vectors[t.removeprefix("query: ")] for t in texts])
        self.mock_kw_extractor.extract_keywords.return_value = [(k, 0.1) for k in vectors]
        files = ["a.pdf", "b.pdf"]
        name = self.analyzer._cluster_name(files, files, np.array([[1.0, 0.1], [0.9, 0.0]]), set())
        self.assertEqual(name, "Seguro_vida_apolice")

    def test_subfolder_never_repeats_its_parent_name(self):
        # The top keywords only repeat the parent's words: use the next one...
        self.assertEqual(_folder_name(["public license", "license general", "gnu tools"], {"public", "license", "general"}), "Gnu_tools")
        # ...and if every keyword does, no name (the caller uses Cluster_<n>).
        self.assertEqual(_folder_name(["public license", "license"], {"public", "license"}), "")

    def test_undo_removes_nested_folders(self):
        src = self._files(self.root / "src", "a.txt", "b.txt")
        manifest = organize_files({"Space/Planets": ["a.txt"], "Space": ["b.txt"]}, str(src))
        self.assertTrue((src / "Space" / "Planets" / "a.txt").exists())
        undo_organize(manifest)
        self.assertEqual(sorted(os.listdir(src)), ["a.txt", "b.txt"])

    def test_llm_names_a_cluster_through_local_ollama_without_proxies(self):
        reply = io.BytesIO(json.dumps({"response": "<think>hmm</think>\n\"Astronomia e espaço\"\n"}).encode())
        with patch("src.document_analyzer.analyzer.urllib.request.build_opener") as build_opener:
            build_opener.return_value.open.return_value = reply
            name = _llm_folder_name("qwen2.5:1.5b", ["sistema solar", "planetas"], ["lua.txt"])
        self.assertEqual(name, "Astronomia_e_espaço")
        handler = build_opener.call_args.args[0]
        self.assertEqual(handler.proxies, {})  # never via a configured proxy
        request = build_opener.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/generate")
        self.assertEqual(json.loads(request.data)["options"]["temperature"], 0)  # same name every run

    def test_llm_name_cleanup(self):
        def name_for(reply):
            with patch("src.document_analyzer.analyzer.urllib.request.build_opener") as build_opener:
                build_opener.return_value.open.return_value = io.BytesIO(json.dumps({"response": reply}).encode())
                return _llm_folder_name("m", ["k"], ["f"])
        self.assertEqual(name_for("Virus-schedule-influenza-vaccination"), "Virus_schedule_influenza")  # 3 words max
        self.assertIsNone(name_for("Classical音乐"))  # drifted out of the Latin script: keep YAKE's
        self.assertIsNone(name_for("  "))

    def test_llm_failure_keeps_keyword_name(self):
        self.analyzer.llm_names = "some-model"
        self.mock_kw_extractor.extract_keywords.return_value = [("solar system", 0.1)]
        with patch("src.document_analyzer.analyzer.urllib.request.build_opener") as build_opener:
            build_opener.return_value.open.side_effect = OSError("connection refused")
            self.assertEqual(self.analyzer._organize_clusters(["a", "b"], ["a", "b"], [0, 0]), {"Solar_system": ["a", "b"]})

    def test_images_are_read_by_ocr(self):
        src = self._files(self.root / "src", "scan.png")
        with patch("src.document_analyzer.analyzer.ocr_image", return_value="nota fiscal") as ocr:
            self.assertEqual(read_content(str(src / "scan.png")), "nota fiscal")
        ocr.assert_called_once()

    def test_sensitive_files_are_flagged(self):
        # blob.bin has no text (None): pandas turned that into NaN, which is
        # truthy, and the check crashed the whole run.
        src = self._files(self.root / "src", "plain.txt", "other.txt", "blob.bin")
        (src / "id.txt").write_text("CPF 529.982.247-25")
        self.mock_model.encode.return_value = np.eye(4)
        self.mock_kw_extractor.extract_keywords.return_value = [("topic", 0.5)]
        self.analyzer.analyze_directory(str(src))
        self.assertEqual(self.analyzer.last_run["sensitive"], {"id.txt": ["cpf"]})


class TestLanguageCentering(unittest.TestCase):
    STOPWORDS = {"pt": {"de", "o", "a", "que"}, "en": {"the", "of", "and", "is"}}

    def test_detect_languages_by_stopword_count(self):
        texts = ["o gato de que a casa", "the cat is out of the house", "receita.txt"]
        detected = _detect_languages(texts, self.STOPWORDS)
        # A text with no stopwords at all has no detectable language.
        self.assertEqual(detected.tolist(), ["pt", "en", ""])

    def test_centering_removes_language_offset(self):
        """Two topics x two languages, with a language offset bigger than the
        topic difference: raw, same-language pairs are closest; centred, the
        same topic across languages is."""
        topic = {"A": np.array([1.0, 0, 0]), "B": np.array([0, 1.0, 0])}
        offset = {"pt": np.array([0, 0, 3.0]), "en": np.array([0, 0, -3.0])}
        rows = [(t, l) for l in ("pt", "en") for t in ("A", "B")]
        emb = np.array([topic[t] + offset[l] for t, l in rows])
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        languages = np.array([l for _, l in rows])

        def cos(m, i, j):
            return m[i] @ m[j]
        a_pt, b_pt, a_en = 0, 1, 2
        self.assertGreater(cos(emb, a_pt, b_pt), cos(emb, a_pt, a_en))

        centred = _center_by_language(emb, languages)
        self.assertGreater(cos(centred, a_pt, a_en), cos(centred, a_pt, b_pt))
        np.testing.assert_allclose(np.linalg.norm(centred, axis=1), 1.0)

    def test_single_language_is_centred_on_the_folder_mean(self):
        emb = np.random.default_rng(0).random((4, 3)) + 5  # a large shared part, like e5's
        centred = _center_by_language(emb, np.array(["pt", "pt", "pt", "en"]))
        np.testing.assert_allclose(np.linalg.norm(centred, axis=1), 1.0)
        self.assertLess(np.linalg.norm(centred.mean(axis=0)), 0.5)  # was ~1: every vector alike


class TestStopwords(unittest.TestCase):
    """Uses the real yake.KeywordExtractor, unlike TestDocumentAnalyzer."""

    def test_single_language_gets_yakes_list_and_spoken_words(self):
        words = _stopwords(["pt"])
        self.assertIn("para", words)   # YAKE's
        self.assertIn("então", words)  # speech: YAKE's list lacks it

    def test_unions_both_languages(self):
        merged = _stopwords(["pt", "en"])
        self.assertIn("para", merged)   # Portuguese
        self.assertIn("the", merged)    # English

    def test_unknown_language_falls_back_instead_of_emptying(self):
        merged = _stopwords(["en", "zzz"])
        self.assertIn("the", merged)


if __name__ == '__main__':
    unittest.main()