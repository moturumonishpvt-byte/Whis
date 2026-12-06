"""Unit and integration tests for core.model_manager subsystem."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from core.model_manager import (
    ConcurrencyLimitError,
    ModelEntry,
    ModelFilePathError,
    ModelManager,
    ModelNotFoundError,
    ModelRegistry,
    PortConflictError,
    RegistryConfigError,
    RuntimeSettings,
    ServerExecutableNotFoundError,
    ServerManager,
    ServerProcessInfo,
    ServerStartupError,
    ServerTimeoutError,
    check_server_health,
    is_port_in_use,
    wait_until_ready,
)


class TestModelRegistry(unittest.TestCase):
    """Test registry loading, validation, and path resolution."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config_dir = self.root / "config"
        self.config_dir.mkdir(parents=True)
        self.registry_file = self.config_dir / "model_registry.json"

        # Create dummy model file
        self.model_dir = self.root / "models" / "test"
        self.model_dir.mkdir(parents=True)
        self.model_file = self.model_dir / "model.gguf"
        self.model_file.write_text("dummy model content")

        self.valid_data = {
            "version": "1.0",
            "runtime": {
                "engine": "llama.cpp",
                "host": "127.0.0.1",
                "device": "cpu",
                "gpu_layers": 0,
                "default_context": 2048,
                "threads": 2,
                "loading_strategy": "on_demand",
                "max_heavy_models_loaded": 1,
            },
            "models": {
                "test_model": {
                    "name": "Test Model",
                    "path": "models/test/model.gguf",
                    "port": 9999,
                    "role": "primary_assistant",
                }
            },
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_valid_registry(self):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(self.valid_data, f)

        reg = ModelRegistry(registry_path=self.registry_file, project_root=self.root)
        self.assertEqual(reg.runtime.engine, "llama.cpp")
        self.assertEqual(reg.runtime.threads, 2)
        self.assertEqual(reg.runtime.gpu_layers, 0)
        self.assertTrue(reg.contains("test_model"))

        entry = reg.get("test_model")
        self.assertEqual(entry.name, "Test Model")
        self.assertEqual(entry.port, 9999)
        self.assertEqual(entry.path, self.model_file)
        self.assertFalse(entry.is_multimodal)
        self.assertFalse(entry.is_embedding)
        self.assertFalse(entry.is_reranker)

    def test_missing_registry_file(self):
        missing_path = self.root / "missing.json"
        with self.assertRaises(RegistryConfigError):
            ModelRegistry(registry_path=missing_path, project_root=self.root)

    def test_invalid_json_format(self):
        self.registry_file.write_text("{ broken json: ")
        with self.assertRaises(RegistryConfigError):
            ModelRegistry(registry_path=self.registry_file, project_root=self.root)

    def test_missing_required_model_fields(self):
        data = {
            "runtime": {},
            "models": {
                "incomplete": {
                    "name": "Incomplete",
                    # missing path and port
                }
            },
        }
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(data, f)

        with self.assertRaises(RegistryConfigError):
            ModelRegistry(registry_path=self.registry_file, project_root=self.root)

    def test_model_not_found(self):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(self.valid_data, f)

        reg = ModelRegistry(registry_path=self.registry_file, project_root=self.root)
        with self.assertRaises(ModelNotFoundError):
            reg.get("non_existent_model")

    def test_validate_model_files_success(self):
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(self.valid_data, f)

        reg = ModelRegistry(registry_path=self.registry_file, project_root=self.root)
        # Should not raise
        reg.validate_model_files("test_model")

    def test_validate_model_files_missing_path(self):
        self.model_file.unlink()
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(self.valid_data, f)

        reg = ModelRegistry(registry_path=self.registry_file, project_root=self.root)
        with self.assertRaises(ModelFilePathError):
            reg.validate_model_files("test_model")

    def test_validate_multimodal_projector_missing(self):
        data = {
            "runtime": {},
            "models": {
                "vision": {
                    "name": "Vision Model",
                    "path": "models/test/model.gguf",
                    "projector": "models/test/missing_mmproj.gguf",
                    "port": 9998,
                    "role": "vision",
                }
            },
        }
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(data, f)

        reg = ModelRegistry(registry_path=self.registry_file, project_root=self.root)
        with self.assertRaises(ModelFilePathError):
            reg.validate_model_files("vision")


class TestServerCommandConstruction(unittest.TestCase):
    """Test command argument generation for various model roles."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        # Create a mock executable file so ServerManager accepts it
        self.fake_exe = self.root / "llama-server.exe"
        self.fake_exe.write_text("fake binary")

        self.server_mgr = ServerManager(executable_path=self.fake_exe, project_root=self.root)
        self.runtime = RuntimeSettings(
            engine="llama.cpp",
            host="127.0.0.1",
            device="cpu",
            gpu_layers=0,
            default_context=2048,
            threads=2,
            loading_strategy="on_demand",
            max_heavy_models_loaded=1,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_standard_chat_command(self):
        entry = ModelEntry(
            id="assistant",
            name="Qwen3.5-4B",
            path=Path("/models/qwen.gguf"),
            port=9930,
            role="primary_assistant",
        )
        cmd = self.server_mgr.build_command(entry, self.runtime)
        self.assertIn("--model", cmd)
        self.assertIn(str(entry.path), cmd)
        self.assertIn("--host", cmd)
        self.assertIn("127.0.0.1", cmd)
        self.assertIn("--port", cmd)
        self.assertIn("9930", cmd)
        self.assertIn("-ngl", cmd)
        self.assertIn("0", cmd)
        self.assertIn("--threads", cmd)
        self.assertIn("2", cmd)
        self.assertIn("--ctx-size", cmd)
        self.assertIn("2048", cmd)
        self.assertEqual(
            self.server_mgr.determine_api_endpoint(entry, "127.0.0.1", 9930),
            "http://127.0.0.1:9930/v1/chat/completions",
        )

    def test_multimodal_vision_command(self):
        entry = ModelEntry(
            id="vision",
            name="Qwen3-VL-4B",
            path=Path("/models/qwen_vl.gguf"),
            projector=Path("/models/mmproj.gguf"),
            port=9934,
            role="vision",
        )
        cmd = self.server_mgr.build_command(entry, self.runtime)
        self.assertIn("--mmproj", cmd)
        self.assertIn(str(entry.projector), cmd)
        self.assertEqual(
            self.server_mgr.determine_api_endpoint(entry, "127.0.0.1", 9934),
            "http://127.0.0.1:9934/v1/chat/completions",
        )

    def test_embeddings_command(self):
        entry = ModelEntry(
            id="embeddings",
            name="Qwen3-Embedding-4B",
            path=Path("/models/emb.gguf"),
            port=9933,
            role="embeddings",
        )
        cmd = self.server_mgr.build_command(entry, self.runtime)
        self.assertIn("--embeddings", cmd)
        self.assertEqual(
            self.server_mgr.determine_api_endpoint(entry, "127.0.0.1", 9933),
            "http://127.0.0.1:9933/v1/embeddings",
        )

    def test_reranker_command(self):
        entry = ModelEntry(
            id="reranker",
            name="BGE-Reranker-v2-M3",
            path=Path("/models/rerank.gguf"),
            port=9932,
            role="reranking",
        )
        cmd = self.server_mgr.build_command(entry, self.runtime)
        self.assertIn("--reranking", cmd)
        self.assertEqual(
            self.server_mgr.determine_api_endpoint(entry, "127.0.0.1", 9932),
            "http://127.0.0.1:9932/v1/rerank",
        )


class TestExternalServerDiscovery(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.fake_exe = self.root / "llama-server.exe"
        self.fake_exe.write_text("fake binary")
        self.manager = ServerManager(executable_path=self.fake_exe, project_root=self.root)
        self.entry = ModelEntry(
            id="lfm230m",
            name="LFM2.5-230M",
            path=(self.root / "lfm.gguf").resolve(),
            port=9939,
            role="primary_conversation",
        )
        self.entry.path.write_text("dummy")
        self.runtime = RuntimeSettings()

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("core.model_manager.server_manager.ServerManager._health_is_ok", return_value=True)
    @patch("core.model_manager.server_manager.ServerManager._find_listener_pid", return_value=11608)
    @patch("core.model_manager.server_manager.psutil.Process")
    def test_matching_external_230m_is_reused(self, mock_process, mock_pid, mock_health):
        proc = mock_process.return_value
        proc.exe.return_value = str(self.fake_exe)
        proc.cmdline.return_value = [
            str(self.fake_exe), "--model", str(self.entry.path),
            "--host", "127.0.0.1", "--port", "9939",
        ]
        info = self.manager.discover_external_server(self.entry)
        self.assertIsNotNone(info)
        self.assertFalse(info.owned)
        self.assertEqual(info.pid, 11608)
        self.assertEqual(info.endpoint, "http://127.0.0.1:9939/v1/chat/completions")

    @patch("core.model_manager.server_manager.ServerManager._health_is_ok", return_value=True)
    @patch("core.model_manager.server_manager.ServerManager._find_listener_pid", return_value=18976)
    @patch("core.model_manager.server_manager.psutil.Process")
    def test_mismatched_external_coder_is_rejected(self, mock_process, mock_pid, mock_health):
        proc = mock_process.return_value
        proc.exe.return_value = str(self.fake_exe)
        proc.cmdline.return_value = [
            str(self.fake_exe), "--model", str(self.root / "qwen-coder-1.5b.gguf"),
        ]
        info = self.manager.discover_external_server(self.entry)
        self.assertIsNone(info)

    def test_external_is_never_stopped(self):
        info = ServerProcessInfo(
            model_id="lfm230m",
            pid=11608,
            process=None,
            host="127.0.0.1",
            port=9939,
            endpoint="http://127.0.0.1:9939/v1/chat/completions",
            command=[],
            owned=False,
        )
        mock_process = MagicMock()
        info.process = mock_process
        info.owned = False
        self.manager.stop_process(info)
        mock_process.terminate.assert_not_called()


class TestServerProcessAndHealthCheck(unittest.TestCase):
    """Test process startup, readiness health checks, and shutdown with mocking."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.fake_exe = self.root / "llama-server.exe"
        self.fake_exe.write_text("fake binary")

        self.server_mgr = ServerManager(executable_path=self.fake_exe, project_root=self.root)
        self.runtime = RuntimeSettings()
        self.entry = ModelEntry(
            id="test_model",
            name="Test Model",
            path=Path("/models/test.gguf"),
            port=9930,
            role="primary_assistant",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("core.model_manager.server_manager.is_port_in_use", return_value=True)
    def test_port_conflict_prevents_startup(self, mock_port):
        with self.assertRaises(PortConflictError):
            self.server_mgr.start_server(self.entry, self.runtime)

    @patch("core.model_manager.server_manager.is_port_in_use", return_value=False)
    @patch("core.model_manager.server_manager.wait_until_ready", return_value=True)
    @patch("subprocess.Popen")
    def test_successful_server_startup(self, mock_popen, mock_ready, mock_port):
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.poll.return_value = None
        mock_popen.return_value = mock_proc

        info = self.server_mgr.start_server(self.entry, self.runtime, startup_timeout=5.0)
        self.assertEqual(info.pid, 12345)
        self.assertTrue(self.server_mgr.is_server_running("test_model"))
        self.assertEqual(info.endpoint, "http://127.0.0.1:9930/v1/chat/completions")

        # Second launch returns existing instance (duplicate launch prevention)
        info2 = self.server_mgr.start_server(self.entry, self.runtime)
        self.assertEqual(info2.pid, 12345)
        self.assertEqual(mock_popen.call_count, 1)

    @patch("core.model_manager.server_manager.is_port_in_use", return_value=False)
    @patch("core.model_manager.server_manager.wait_until_ready", return_value=False)
    @patch("subprocess.Popen")
    def test_server_startup_timeout(self, mock_popen, mock_ready, mock_port):
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.poll.return_value = None
        mock_popen.return_value = mock_proc

        with self.assertRaises(ServerTimeoutError):
            self.server_mgr.start_server(self.entry, self.runtime, startup_timeout=1.0)

        # Ensure process was terminated
        mock_proc.terminate.assert_called_once()
        self.assertFalse(self.server_mgr.is_server_running("test_model"))

    @patch("core.model_manager.server_manager.is_port_in_use", return_value=False)
    @patch("core.model_manager.server_manager.wait_until_ready", return_value=False)
    @patch("subprocess.Popen")
    def test_server_premature_exit_error(self, mock_popen, mock_ready, mock_port):
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.poll.return_value = 1  # Exited with error
        mock_proc.communicate.return_value = ("", "CUDA driver not found")
        mock_popen.return_value = mock_proc

        with self.assertRaises(ServerStartupError) as ctx:
            self.server_mgr.start_server(self.entry, self.runtime, startup_timeout=1.0)

        self.assertIn("exited prematurely with code 1", str(ctx.exception))
        self.assertIn("CUDA driver not found", str(ctx.exception))

    @patch("core.model_manager.server_manager.is_port_in_use", return_value=False)
    @patch("core.model_manager.server_manager.wait_until_ready", return_value=True)
    @patch("subprocess.Popen")
    def test_server_graceful_and_forced_shutdown(self, mock_popen, mock_ready, mock_port):
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_proc.poll.return_value = None
        mock_popen.return_value = mock_proc

        self.server_mgr.start_server(self.entry, self.runtime)
        self.assertTrue(self.server_mgr.is_server_running("test_model"))

        # Stop server
        stopped = self.server_mgr.stop_server("test_model", graceful_timeout=1.0)
        self.assertTrue(stopped)
        mock_proc.terminate.assert_called_once()


class TestModelManagerOrchestration(unittest.TestCase):
    """Test ModelManager coordination, auto-eviction, and status reporting."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config_dir = self.root / "config"
        self.config_dir.mkdir(parents=True)
        self.registry_file = self.config_dir / "model_registry.json"

        # Model files
        (self.root / "m1.gguf").write_text("model1")
        (self.root / "m2.gguf").write_text("model2")
        (self.root / "llama-server.exe").write_text("bin")

        self.reg_data = {
            "version": "1.0",
            "runtime": {
                "engine": "llama.cpp",
                "host": "127.0.0.1",
                "device": "cpu",
                "gpu_layers": 0,
                "default_context": 2048,
                "threads": 2,
                "loading_strategy": "on_demand",
                "max_heavy_models_loaded": 1,
            },
            "models": {
                "m1": {
                    "name": "Model 1",
                    "path": "m1.gguf",
                    "port": 9931,
                    "role": "primary_assistant",
                },
                "m2": {
                    "name": "Model 2",
                    "path": "m2.gguf",
                    "port": 9932,
                    "role": "agentic_reasoning",
                },
            },
        }
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(self.reg_data, f)

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("core.model_manager.server_manager.is_port_in_use", return_value=False)
    @patch("core.model_manager.server_manager.wait_until_ready", return_value=True)
    @patch("subprocess.Popen")
    def test_model_switching_with_auto_evict(self, mock_popen, mock_ready, mock_port):
        mock_proc1 = MagicMock()
        mock_proc1.pid = 1111
        mock_proc1.poll.return_value = None

        mock_proc2 = MagicMock()
        mock_proc2.pid = 2222
        mock_proc2.poll.return_value = None

        mock_popen.side_effect = [mock_proc1, mock_proc2]

        mm = ModelManager(
            registry_path=self.registry_file,
            project_root=self.root,
            executable_path=self.root / "llama-server.exe",
            auto_evict=True,
        )

        # 1. Request m1
        ep1 = mm.request_model("m1")
        self.assertEqual(ep1, "http://127.0.0.1:9931/v1/chat/completions")
        self.assertEqual(mm.get_active_model(), "m1")

        # 2. Request m2 -> should auto-evict m1 since max_heavy_models_loaded = 1
        ep2 = mm.request_model("m2")
        self.assertEqual(ep2, "http://127.0.0.1:9932/v1/chat/completions")
        mock_proc1.terminate.assert_called_once()
        self.assertEqual(mm.get_active_model(), "m2")

    @patch("core.model_manager.server_manager.is_port_in_use", return_value=False)
    @patch("core.model_manager.server_manager.wait_until_ready", return_value=True)
    @patch("subprocess.Popen")
    def test_concurrency_limit_error_without_auto_evict(self, mock_popen, mock_ready, mock_port):
        mock_proc1 = MagicMock()
        mock_proc1.pid = 1111
        mock_proc1.poll.return_value = None
        mock_popen.return_value = mock_proc1

        mm = ModelManager(
            registry_path=self.registry_file,
            project_root=self.root,
            executable_path=self.root / "llama-server.exe",
            auto_evict=False,
        )

        mm.request_model("m1")
        with self.assertRaises(ConcurrencyLimitError):
            mm.request_model("m2")

    @patch("core.model_manager.model_manager.check_server_health")
    def test_get_status(self, mock_health):
        mock_health.return_value = (True, 200, '{"status":"ok"}')
        mm = ModelManager(
            registry_path=self.registry_file,
            project_root=self.root,
            executable_path=self.root / "llama-server.exe",
        )
        status_list = mm.list_status()
        self.assertEqual(len(status_list), 2)
        s1 = mm.get_status("m1")
        self.assertEqual(s1.name, "Model 1")
        self.assertFalse(s1.is_running)


if __name__ == "__main__":
    unittest.main()
