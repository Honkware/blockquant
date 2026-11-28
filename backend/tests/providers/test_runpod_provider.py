"""Unit tests for RunPodProvider."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import inspect
import urllib.error
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from blockquant.providers.runpod.provider import RunPodProvider


# Fixtures

@pytest.fixture(autouse=True)
def mock_ssh_key(tmp_path):
    """Provide a fake SSH key pair so RunPodProvider can init."""
    key = tmp_path / "id_rsa"
    key.write_text("fake-private-key\n")
    pub = tmp_path / "id_rsa.pub"
    pub.write_text("ssh-rsa AAAA... test@host\n")
    return key


@pytest.fixture
def fake_pod():
    return {"id": "pod-abc123"}


def _running_pod_with_ssh():
    return {
        "desiredStatus": "RUNNING",
        "runtime": {
            "ports": [
                {"privatePort": 22, "isIpPublic": True, "ip": "1.2.3.4", "publicPort": "2222"}
            ]
        },
    }


def _mock_ssh_exec(mock_ensure_pk, exit_code: int, stdout: bytes = b"", stderr: bytes = b""):
    """Wire paramiko mocks so exec_command returns the given shape."""
    mock_client = MagicMock()
    mock_stdout = MagicMock()
    mock_stdout.channel.recv_exit_status.return_value = exit_code
    mock_stdout.read.return_value = stdout
    mock_stderr = MagicMock()
    mock_stderr.read.return_value = stderr
    mock_client.exec_command.return_value = (None, mock_stdout, mock_stderr)
    mock_client.get_transport.return_value = MagicMock()
    mock_ensure_pk.return_value = MagicMock()
    mock_ensure_pk.return_value.SSHClient.return_value = mock_client
    mock_ensure_pk.return_value.AutoAddPolicy.return_value = "policy"
    return mock_client


# Construction

def test_provider_requires_api_key(mock_ssh_key):
    with pytest.raises(ValueError, match="RunPod API key required"):
        RunPodProvider(api_key="", ssh_key_path=str(mock_ssh_key))


def test_provider_requires_ssh_key():
    with pytest.raises(ValueError, match="SSH private key not found"):
        RunPodProvider(api_key="fake-key", ssh_key_path="/nonexistent/key")


def test_provider_requires_public_key(tmp_path):
    # Only the private key exists, no .pub
    key = tmp_path / "id_rsa_no_pub"
    key.write_text("private")
    with pytest.raises(ValueError, match="SSH public key not found"):
        RunPodProvider(api_key="fake-key", ssh_key_path=str(key))


def test_public_key_loaded(mock_ssh_key):
    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider._pubkey.startswith("ssh-rsa ")


# Launch

@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_launch_injects_public_key(mock_ensure, mock_ssh_key, fake_pod):
    mock_rp = MagicMock()
    mock_rp.create_pod.return_value = fake_pod
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        gpu_type="NVIDIA RTX A4000",
        ssh_key_path=str(mock_ssh_key),
    )
    instance_id = provider.launch({})

    assert instance_id == "pod-abc123"
    _, kwargs = mock_rp.create_pod.call_args
    assert kwargs["gpu_type_id"] == "NVIDIA RTX A4000"
    assert kwargs["cloud_type"] == "ALL"
    assert kwargs["container_disk_in_gb"] == 150
    assert kwargs["volume_in_gb"] == 100
    assert kwargs["start_ssh"] is True
    assert kwargs["support_public_ip"] is True
    # PUBLIC_KEY must be in env.
    assert kwargs["env"]["PUBLIC_KEY"].startswith("ssh-rsa ")


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_launch_merges_user_env(mock_ensure, mock_ssh_key, fake_pod):
    mock_rp = MagicMock()
    mock_rp.create_pod.return_value = fake_pod
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider.launch({"env": {"HF_TOKEN": "secret"}})

    _, kwargs = mock_rp.create_pod.call_args
    assert kwargs["env"]["HF_TOKEN"] == "secret"
    assert kwargs["env"]["PUBLIC_KEY"].startswith("ssh-rsa ")


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_launch_with_network_volume(mock_ensure, mock_ssh_key, fake_pod):
    mock_rp = MagicMock()
    mock_rp.create_pod.return_value = fake_pod
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        ssh_key_path=str(mock_ssh_key),
        network_volume_id="vol-123",
        data_center_id="EU-RO-1",
    )
    provider.launch({})

    _, kwargs = mock_rp.create_pod.call_args
    assert kwargs["network_volume_id"] == "vol-123"
    assert kwargs["data_center_id"] == "EU-RO-1"


# Terminate

def _mock_urlopen_ok():
    cm = MagicMock()
    cm.__enter__.return_value = cm
    cm.__exit__.return_value = False
    return cm


@patch("blockquant.providers.runpod.provider.time.sleep", lambda *_: None)
@patch("blockquant.providers.runpod.provider.urllib.request.urlopen")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_terminate_confirmed_when_pod_gone(mock_ensure, mock_urlopen, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = None  # pod no longer exists -> GONE
    mock_ensure.return_value = mock_rp
    mock_urlopen.return_value = _mock_urlopen_ok()

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.terminate("pod-abc123") is True
    req = mock_urlopen.call_args[0][0]
    assert req.get_method() == "DELETE"
    assert req.full_url == "https://rest.runpod.io/v1/pods/pod-abc123"
    assert req.get_header("Authorization") == "Bearer fake-key"


@patch("blockquant.providers.runpod.provider.time.sleep", lambda *_: None)
@patch("blockquant.providers.runpod.provider.urllib.request.urlopen")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_terminate_confirmed_via_exited_status(mock_ensure, mock_urlopen, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = {"desiredStatus": "EXITED"}
    mock_ensure.return_value = mock_rp
    mock_urlopen.return_value = _mock_urlopen_ok()

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.terminate("pod-abc123") is True


@patch("blockquant.providers.runpod.provider.time.sleep", lambda *_: None)
@patch("blockquant.providers.runpod.provider.urllib.request.urlopen")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_terminate_recovers_when_pod_gone_despite_api_error(mock_ensure, mock_urlopen, mock_ssh_key):
    """REST DELETE keeps erroring, but the pod is in fact gone -> confirmed."""
    mock_rp = MagicMock()
    mock_urlopen.side_effect = RuntimeError("network")
    mock_rp.get_pod.return_value = None
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.terminate("pod-abc123") is True


@patch("blockquant.providers.runpod.provider.time.sleep", lambda *_: None)
@patch("blockquant.providers.runpod.provider.urllib.request.urlopen")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_terminate_unconfirmed_returns_false(mock_ensure, mock_urlopen, mock_ssh_key):
    """Pod stays RUNNING and terminate keeps failing -> returns False, no raise."""
    mock_rp = MagicMock()
    mock_urlopen.side_effect = RuntimeError("network")
    mock_rp.get_pod.return_value = {"desiredStatus": "RUNNING"}
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.terminate("pod-abc123", verify_timeout=1, poll_interval=0) is False


@patch("blockquant.providers.runpod.provider.urllib.request.urlopen")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_terminate_no_verify_returns_request_result(mock_ensure, mock_urlopen, mock_ssh_key):
    mock_rp = MagicMock()
    mock_ensure.return_value = mock_rp
    mock_urlopen.return_value = _mock_urlopen_ok()

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.terminate("pod-abc123", verify=False) is True
    assert mock_urlopen.call_count == 1
    mock_rp.get_pod.assert_not_called()


@patch("blockquant.providers.runpod.provider.urllib.request.urlopen")
def test_terminate_treats_http_404_as_already_gone(mock_urlopen, mock_ssh_key):
    mock_urlopen.side_effect = urllib.error.HTTPError(
        "https://rest.runpod.io/v1/pods/pod-abc123", 404, "Not Found", {}, None
    )
    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.terminate("pod-abc123", verify=False) is True


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_pod_status(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_ensure.return_value = mock_rp
    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))

    mock_rp.get_pod.return_value = {"desiredStatus": "RUNNING"}
    assert provider.get_pod_status("pod-abc123") == "RUNNING"

    mock_rp.get_pod.return_value = None
    assert provider.get_pod_status("pod-abc123") == "GONE"


# SSH endpoint polling

@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_ssh_endpoint_ready(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    endpoint = provider._get_ssh_endpoint("pod-abc123", timeout=2)
    assert endpoint == {"host": "1.2.3.4", "port": 2222}


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_ssh_endpoint_terminal_state(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = {"desiredStatus": "EXITED"}
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    with pytest.raises(RuntimeError, match="terminal state: EXITED"):
        provider._get_ssh_endpoint("pod-abc123", timeout=1, interval=0.1)


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_ssh_endpoint_timeout(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = {
        "desiredStatus": "RUNNING",
        "runtime": {"ports": []},
    }
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    with pytest.raises(TimeoutError):
        provider._get_ssh_endpoint("pod-abc123", timeout=0.2, interval=0.1)


# SSH keepalive is set

@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_ssh_keepalive_set(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    mock_client = _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"ok")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider.run("pod-abc123", "echo ok")

    mock_client.get_transport.return_value.set_keepalive.assert_called_with(30)


# Bootstrap

@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_bootstrap_success(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"ok")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.bootstrap("pod-abc123") is True


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_bootstrap_short_circuits_when_marker_present(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    # First call (marker check) returns "yes", so bootstrap early-exits.
    mock_client = _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"yes\n")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.bootstrap("pod-abc123") is True
    # Fast-path: interpreter probe + torch-version check + marker check = 3 calls.
    # No apt-get / pip-install should run.
    assert mock_client.exec_command.call_count == 3


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_bootstrap_system_packages_fail(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    _mock_ssh_exec(mock_ensure_pk, exit_code=1, stdout=b"", stderr=b"apt failed")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.bootstrap("pod-abc123") is False


# run / get_progress / is_pipeline_running

@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_run_command(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"nvidia-smi output")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    result = provider.run("pod-abc123", "nvidia-smi")

    assert result["code"] == 0
    assert "nvidia-smi output" in result["stdout"]


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_progress_returns_tailed_log(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"[quantize] 4.5 bpw complete\n")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert "[quantize]" in provider.get_progress("pod-abc123")


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_is_pipeline_running_true(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"running\n")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.is_pipeline_running("pod-abc123") is True


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_is_pipeline_running_false(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"done\n")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.is_pipeline_running("pod-abc123") is False


# get_result

@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_result_parses_json(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    payload = b'{"status": "complete", "outputs": [{"variant": "4.5", "path": "/w/out"}], "total_time": 123.4}'
    _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=payload)

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider._pod_id = "pod-abc123"

    result = provider.get_result()
    assert result["status"] == "complete"
    assert result["outputs"][0]["variant"] == "4.5"


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_result_none_when_empty(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"")

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider._pod_id = "pod-abc123"
    assert provider.get_result() is None


# run_pipeline starts background process

@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_run_pipeline_is_non_blocking(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_ensure_rp.return_value = mock_rp
    mock_client = _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"12345\n")
    # SFTP mock
    mock_sftp = MagicMock()
    mock_file = MagicMock()
    mock_sftp.file.return_value.__enter__ = MagicMock(return_value=mock_file)
    mock_sftp.file.return_value.__exit__ = MagicMock(return_value=False)
    mock_client.open_sftp.return_value = mock_sftp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    result = provider.run_pipeline(
        instance_id="pod-abc123",
        model_id="qwen/Qwen3-8B",
        format="exl3",
        variants=["4.5"],
        hf_token="tok",
    )
    assert result["status"] == "started"
    # The launch command must use nohup + background.
    launched = [c for c in mock_client.exec_command.call_args_list if "nohup" in str(c)]
    assert launched, "expected a nohup-based launch command"


def _make_pipeline_provider_and_client(mock_ensure_rp, mock_ensure_pk, mock_ssh_key,
                                       gpu_count: int = 1):
    """Helper: wire SSH + SFTP mocks and return (provider, mock_client)."""
    mock_rp = MagicMock()
    mock_rp.get_pod.return_value = _running_pod_with_ssh()
    mock_rp.api_key = "test-api-key"
    mock_ensure_rp.return_value = mock_rp
    mock_client = _mock_ssh_exec(mock_ensure_pk, exit_code=0, stdout=b"12345\n")
    mock_sftp = MagicMock()
    mock_file = MagicMock()
    mock_sftp.file.return_value.__enter__ = MagicMock(return_value=mock_file)
    mock_sftp.file.return_value.__exit__ = MagicMock(return_value=False)
    mock_client.open_sftp.return_value = mock_sftp
    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key),
                              gpu_count=gpu_count)
    return provider, mock_client


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_run_pipeline_config_contains_pod_and_key(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    """Config JSON carries pod_id, keep_pod, and the key the pod needs to
    self-terminate (uploaded 0600 and shredded by quant.py after reading)."""
    provider, _ = _make_pipeline_provider_and_client(
        mock_ensure_rp, mock_ensure_pk, mock_ssh_key
    )
    uploaded: dict[str, bytes] = {}

    def _capture(instance_id, data, remote_path, mode=None):
        uploaded[remote_path] = data

    with patch.object(provider, "_upload_bytes", side_effect=_capture):
        result = provider.run_pipeline(
            instance_id="pod-abc123",
            model_id="qwen/Qwen3-8B",
            format="exl3",
            variants=["4.5"],
            hf_token="tok",
        )

    assert result["status"] == "started"
    assert "/root/bq-config.json" in uploaded, "bq-config.json not uploaded"
    cfg = json.loads(uploaded["/root/bq-config.json"])
    assert cfg["pod_id"] == "pod-abc123"
    assert "runpod_api_key" in cfg
    assert cfg["keep_pod"] is False


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_run_pipeline_keep_pod_true_honored(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    """keep_pod=True must propagate into the uploaded config JSON."""
    provider, _ = _make_pipeline_provider_and_client(
        mock_ensure_rp, mock_ensure_pk, mock_ssh_key
    )
    uploaded: dict[str, bytes] = {}

    def _capture(instance_id, data, remote_path, mode=None):
        uploaded[remote_path] = data

    with patch.object(provider, "_upload_bytes", side_effect=_capture):
        provider.run_pipeline(
            instance_id="pod-abc123",
            model_id="qwen/Qwen3-8B",
            format="exl3",
            variants=["4.5"],
            keep_pod=True,
        )

    cfg = json.loads(uploaded["/root/bq-config.json"])
    assert cfg["keep_pod"] is True


@patch("blockquant.providers.runpod.provider.time.sleep", return_value=None)
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_pod_resilient_retries_transient_errors(mock_ensure, mock_sleep, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.side_effect = [RuntimeError("connection reset by peer"), _running_pod_with_ssh()]
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    pod = provider._get_pod_resilient("pod-abc123")

    assert pod["desiredStatus"] == "RUNNING"
    assert mock_rp.get_pod.call_count == 2
    mock_sleep.assert_called_once()


@patch("blockquant.providers.runpod.provider.time.sleep", return_value=None)
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_pod_resilient_does_not_retry_non_transient(mock_ensure, mock_sleep, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_pod.side_effect = ValueError("bad request")
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    with pytest.raises(ValueError, match="bad request"):
        provider._get_pod_resilient("pod-abc123")

    assert mock_rp.get_pod.call_count == 1
    mock_sleep.assert_not_called()


@patch("blockquant.providers.runpod.provider.time.sleep", return_value=None)
@patch("blockquant.providers.runpod.provider._ensure_paramiko")
def test_run_retries_transient_exec_error(mock_ensure_pk, mock_sleep, mock_ssh_key):
    fake_paramiko = MagicMock()
    fake_paramiko.SSHException = RuntimeError
    mock_ensure_pk.return_value = fake_paramiko
    first_client = MagicMock()
    second_client = MagicMock()

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    with patch.object(provider, "_connect_ssh", side_effect=[first_client, second_client]) as connect:
        with patch.object(
            provider,
            "_exec",
            side_effect=[RuntimeError("connection reset"), {"stdout": "ok", "stderr": "", "code": 0}],
        ):
            result = provider.run("pod-abc123", "echo ok", retries=2)

    assert result["stdout"] == "ok"
    assert connect.call_count == 2
    assert first_client.close.called
    assert second_client.close.called
    mock_sleep.assert_called_once()


@patch("blockquant.providers.runpod.provider.time.sleep", return_value=None)
@patch("blockquant.providers.runpod.provider._ensure_paramiko")
def test_sftp_put_retries_transient_write_error(mock_ensure_pk, mock_sleep, mock_ssh_key):
    fake_paramiko = MagicMock()
    fake_paramiko.SSHException = RuntimeError
    mock_ensure_pk.return_value = fake_paramiko
    first_client = MagicMock()
    second_client = MagicMock()
    first_sftp = MagicMock()
    second_sftp = MagicMock()
    first_client.open_sftp.return_value = first_sftp
    second_client.open_sftp.return_value = second_sftp
    attempts = []

    def flaky_put(sftp):
        attempts.append(sftp)
        if len(attempts) == 1:
            raise EOFError("dropped")
        return "ok"

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    with patch.object(provider, "_connect_ssh", side_effect=[first_client, second_client]):
        result = provider._sftp_put_with_retry("pod-abc123", flaky_put, retries=2)

    assert result == "ok"
    assert attempts == [first_sftp, second_sftp]
    assert first_sftp.close.called
    assert second_sftp.close.called
    mock_sleep.assert_called_once()


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_run_pipeline_does_not_put_tokens_on_command_line(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    provider, mock_client = _make_pipeline_provider_and_client(
        mock_ensure_rp, mock_ensure_pk, mock_ssh_key
    )

    provider.run_pipeline(
        instance_id="pod-abc123",
        model_id="qwen/Qwen3-8B",
        format="exl3",
        variants=["4.5"],
        hf_token="hf-secret-token",
    )

    commands = "\n".join(str(call.args[0]) for call in mock_client.exec_command.call_args_list)
    assert "hf-secret-token" not in commands
    assert "fake-key" not in commands


# Cost

@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_cost_per_hour_live(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_gpu.return_value = {
        "id": "NVIDIA H100 80GB HBM3",
        "communityPrice": 1.85,
        "securePrice": 2.99,
    }
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        gpu_type="NVIDIA H100 80GB HBM3",
        ssh_key_path=str(mock_ssh_key),
    )
    assert provider.get_cost_per_hour() == 1.85


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_cost_per_hour_falls_back_to_secure(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_gpu.return_value = {
        "id": "NVIDIA H100 80GB HBM3",
        "communityPrice": None,
        "securePrice": 2.99,
    }
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        gpu_type="NVIDIA H100 80GB HBM3",
        ssh_key_path=str(mock_ssh_key),
    )
    assert provider.get_cost_per_hour() == 2.99


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_cost_per_hour_static_fallback_on_error(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_gpu.side_effect = RuntimeError("network")
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        gpu_type="NVIDIA H100 80GB HBM3",
        ssh_key_path=str(mock_ssh_key),
    )
    # The static fallback is the SECURE rate, so it has to track what the card
    # really bills: this one lists at $3.49, not the $1.99 carried before.
    assert provider.get_cost_per_hour() == 3.49


# calibration and cloud defaults

def _pipeline_cfg(mock_ensure_rp, mock_ensure_pk, mock_ssh_key, gpu_count: int = 1,
                  **kwargs) -> dict:
    provider, _ = _make_pipeline_provider_and_client(
        mock_ensure_rp, mock_ensure_pk, mock_ssh_key, gpu_count=gpu_count
    )
    uploaded: dict[str, bytes] = {}
    with patch.object(provider, "_upload_bytes",
                      side_effect=lambda i, d, path, mode=None: uploaded.__setitem__(path, d)):
        provider.run_pipeline(instance_id="pod-abc123", model_id="qwen/Qwen3-8B",
                              format="exl3", variants=["4.5"], hf_token="tok", **kwargs)
    return json.loads(uploaded["/root/bq-config.json"])


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_cfg_omits_calibration_when_unset(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    """No cal_rows/cal_cols in the cfg means the converter uses its own
    250x2048. The profile presets used to carry a copy of those numbers, which
    pinned every job against whatever exllamav3 does."""
    cfg = _pipeline_cfg(mock_ensure_rp, mock_ensure_pk, mock_ssh_key)
    assert "cal_rows" not in cfg
    assert "cal_cols" not in cfg
    assert "head_bits" not in cfg or cfg["head_bits"] is None


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_cfg_carries_calibration_when_asked(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    cfg = _pipeline_cfg(mock_ensure_rp, mock_ensure_pk, mock_ssh_key,
                        cal_rows=512, cal_cols=4096)
    assert cfg["cal_rows"] == 512
    assert cfg["cal_cols"] == 4096


def test_default_cloud_searches_both_pools():
    """Stock blips per pool, so pinning one hides half the fleet."""
    default = inspect.signature(RunPodProvider.__init__).parameters["cloud_type"].default
    assert default == "ALL"


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_get_cost_per_hour_unknown_gpu(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_gpu.return_value = None
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        gpu_type="NVIDIA Imaginary GPU",
        ssh_key_path=str(mock_ssh_key),
    )
    # An unrecognised card is priced high, not at $2.00. The old default sat
    # below the high-end tier, so an unlisted expensive card -- "NVIDIA H200
    # NVL", whose id is not "NVIDIA H200" -- cleared a $2.10 cap and billed
    # $3.79/hr. Skipping a cheap new card costs nothing by comparison.
    assert provider.get_cost_per_hour() == 9.99


# is_pipeline_running: pgrep self-match

def test_is_pipeline_running_pattern_cannot_self_match(mock_ssh_key):
    """The pgrep pattern must match a real quant.py cmdline but never the probe
    command that carries it (the bash -c wrapper's own cmdline contains the
    pattern text; a self-match reports dead quants as running forever)."""
    import re
    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider.run = MagicMock(return_value={"stdout": "done"})
    assert provider.is_pipeline_running("pod-1") is False
    cmd = provider.run.call_args[0][1]
    m = re.search(r"pgrep -f '([^']+)'", cmd)
    assert m, cmd
    pat = m.group(1)
    assert re.search(pat, "python /root/quant.py"), pat
    assert not re.search(pat, cmd), f"pattern self-matches its own probe: {cmd}"


def test_is_pipeline_running_matches_the_baked_script_path(mock_ssh_key):
    """run_pipeline launches the baked /opt/blockquant/quant.py whenever the
    image has one, which is every current image. Probing only REMOTE_SCRIPT read
    "done" on the first poll of every baked run, so the controller killed the pod
    ~30s in and no job could finish."""
    import re
    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider.run = MagicMock(return_value={"stdout": "running"})
    assert provider.is_pipeline_running("pod-1") is True
    pat = re.search(r"pgrep -f '([^']+)'", provider.run.call_args[0][1]).group(1)
    assert re.search(pat, f"/usr/bin/python {RunPodProvider._BAKED_REMOTE_QUANT}"), pat


def test_is_pipeline_running_fails_closed_without_pgrep(mock_ssh_key):
    """A pod whose image ships no procps must not read as finished: the probe
    answers "running" and the stall/max-runtime bounds end the run instead."""
    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider.run = MagicMock(return_value={"stdout": "running"})
    provider.is_pipeline_running("pod-1")
    cmd = provider.run.call_args[0][1]
    assert "command -v pgrep" in cmd and "echo running" in cmd, cmd


# GPU count: one pod, N cards

@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_launch_defaults_to_one_gpu(mock_ensure, mock_ssh_key, fake_pod):
    """Every existing job asks for nothing and must keep getting one card."""
    mock_rp = MagicMock()
    mock_rp.create_pod.return_value = fake_pod
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider.launch({})

    _, kwargs = mock_rp.create_pod.call_args
    assert kwargs["gpu_count"] == 1
    assert inspect.signature(RunPodProvider.__init__).parameters["gpu_count"].default == 1


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_launch_passes_gpu_count(mock_ensure, mock_ssh_key, fake_pod):
    """The SDK defaults gpu_count to 1, so leaving it out of create_pod is how
    every pod came back single-GPU regardless of what was asked for."""
    mock_rp = MagicMock()
    mock_rp.create_pod.return_value = fake_pod
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", gpu_count=4,
                              ssh_key_path=str(mock_ssh_key))
    provider.launch({})

    _, kwargs = mock_rp.create_pod.call_args
    assert kwargs["gpu_count"] == 4


def test_gpu_count_below_one_is_rejected(mock_ssh_key):
    with pytest.raises(ValueError, match="gpu_count must be at least 1"):
        RunPodProvider(api_key="fake-key", gpu_count=0, ssh_key_path=str(mock_ssh_key))


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_cost_per_hour_covers_every_card_in_the_pod(mock_ensure, mock_ssh_key):
    """The catalogue prices one card. Reporting that as the pod's rate would
    understate a 4-GPU pod by 4x, and --max-price is checked against it, so the
    cap would wave through a pod costing four times what it allows."""
    mock_rp = MagicMock()
    mock_rp.get_gpu.return_value = {"securePrice": 1.85, "communityPrice": 1.60}
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        gpu_type="NVIDIA H100 80GB HBM3",
        gpu_count=4,
        cloud_type="SECURE",
        ssh_key_path=str(mock_ssh_key),
    )
    assert provider.get_cost_per_hour() == pytest.approx(4 * 1.85)


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_cost_per_hour_static_fallback_also_covers_the_pod(mock_ensure, mock_ssh_key):
    """A price-lookup hiccup falls back to the static table, which is per-card
    too; the multiplier has to survive that path or the cap fails open on
    exactly the runs where the live price was unavailable."""
    mock_rp = MagicMock()
    mock_rp.get_gpu.side_effect = RuntimeError("boom")
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        gpu_type="NVIDIA H100 80GB HBM3",
        gpu_count=2,
        ssh_key_path=str(mock_ssh_key),
    )
    assert provider.get_cost_per_hour() == pytest.approx(2 * 3.49)


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_pinned_cloud_does_not_fall_back_to_other_pool_price(mock_ensure, mock_ssh_key):
    """Pinned SECURE or COMMUNITY must not silently use the other pool's price."""
    mock_rp = MagicMock()
    mock_rp.get_gpu.return_value = {
        "id": "NVIDIA H100 80GB HBM3",
        "securePrice": None,
        "communityPrice": 1.50,
    }
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(
        api_key="fake-key",
        gpu_type="NVIDIA H100 80GB HBM3",
        cloud_type="SECURE",
        ssh_key_path=str(mock_ssh_key),
    )
    # Falls back to static SECURE price (3.49), never communityPrice (1.50).
    assert provider.get_cost_per_hour() == 3.49


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_max_gpu_count_reads_the_catalogue(mock_ensure, mock_ssh_key):
    mock_rp = MagicMock()
    mock_rp.get_gpu.return_value = {"maxGpuCount": 8, "securePrice": 1.85}
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", gpu_type="NVIDIA H100 80GB HBM3",
                              ssh_key_path=str(mock_ssh_key))
    assert provider.max_gpu_count() == 8


@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_max_gpu_count_unknown_on_lookup_failure(mock_ensure, mock_ssh_key):
    """None means "no idea", and the launcher then just tries the create. It
    must never read as zero, which would skip every card in the sweep."""
    mock_rp = MagicMock()
    mock_rp.get_gpu.side_effect = RuntimeError("graphql timeout")
    mock_ensure.return_value = mock_rp

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    assert provider.max_gpu_count() is None


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_cfg_carries_gpu_count(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    """quant.py does not read it yet, but exllamav3's convert defaults to
    --devices 0, so the remote side needs to know how many cards it was given
    before it can use more than the first one."""
    assert _pipeline_cfg(mock_ensure_rp, mock_ensure_pk, mock_ssh_key)["gpu_count"] == 1
    cfg = _pipeline_cfg(mock_ensure_rp, mock_ensure_pk, mock_ssh_key, gpu_count=4)
    assert cfg["gpu_count"] == 4


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_a_split_job_turns_kl_off_only_on_the_conversion_pod(mock_ensure_rp, mock_ensure_pk,
                                                            mock_ssh_key, monkeypatch):
    monkeypatch.setenv("BLOCKQUANT_KL_EVAL", "1")
    provider, _ = _make_pipeline_provider_and_client(
        mock_ensure_rp, mock_ensure_pk, mock_ssh_key
    )
    cfgs = []

    def _capture(instance_id, data, remote_path, mode=None):
        if remote_path == "/root/bq-config.json":
            cfgs.append(json.loads(data))

    with patch.object(provider, "_upload_bytes", side_effect=_capture):
        for kw in ({}, {"kl_eval": False},
                   {"kl_only_repos": ["o/M-exl3-4.0bpw"], "drafter_repo": "o/D"}):
            provider.run_pipeline(instance_id="pod-abc123", model_id="qwen/Qwen3-8B",
                                  format="exl3", variants=["4.0"], **kw)
    assert [c["kl_eval"] for c in cfgs] == [True, False, True]
    assert [c["kl_only_repos"] for c in cfgs] == [[], [], ["o/M-exl3-4.0bpw"]]
    assert cfgs[2]["drafter_repo"] == "o/D"


@patch("blockquant.providers.runpod.provider.time.sleep", return_value=None)
@patch("blockquant.providers.runpod.provider._ensure_paramiko")
def test_run_resets_cached_endpoint_on_transient_error(mock_ensure_pk, mock_sleep, mock_ssh_key):
    fake_paramiko = MagicMock()
    fake_paramiko.SSHException = RuntimeError
    mock_ensure_pk.return_value = fake_paramiko
    first_client = MagicMock()
    second_client = MagicMock()

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    provider._ssh_endpoint = {"host": "1.2.3.4", "port": 2222}
    seen_endpoints = []

    def fake_connect(instance_id, retries=20):
        seen_endpoints.append(provider._ssh_endpoint)
        return first_client if len(seen_endpoints) == 1 else second_client

    with patch.object(provider, "_connect_ssh", side_effect=fake_connect):
        with patch.object(
            provider,
            "_exec",
            side_effect=[RuntimeError("reset"), {"stdout": "ok", "stderr": "", "code": 0}],
        ):
            res = provider.run("pod-abc123", "echo ok", retries=2, timeout=45)
    assert res["stdout"] == "ok"
    assert seen_endpoints == [{"host": "1.2.3.4", "port": 2222}, None]


@patch("blockquant.providers.runpod.provider.urllib.request.urlopen")
def test_terminate_404_confirms_without_polling_graphql(mock_urlopen, mock_ssh_key):
    mock_urlopen.side_effect = urllib.error.HTTPError(
        "https://rest.runpod.io/v1/pods/pod-404", 404, "Not Found", {}, None
    )
    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    with patch.object(provider, "get_pod_status", side_effect=RuntimeError("403 Forbidden")) as mock_status:
        assert provider.terminate("pod-404", verify=True, verify_timeout=5, poll_interval=0) is True
        mock_status.assert_not_called()


def test_exec_closes_channel_and_returns_when_stdout_raises(mock_ssh_key):
    import threading

    provider = RunPodProvider(api_key="fake-key", ssh_key_path=str(mock_ssh_key))
    unblock = threading.Event()
    mock_channel = MagicMock()
    mock_channel.close.side_effect = unblock.set

    mock_stdout = MagicMock()
    mock_stdout.channel = mock_channel
    mock_stdout.read.side_effect = TimeoutError("ssh read timed out")

    mock_stderr = MagicMock()
    mock_stderr.read.side_effect = lambda: (unblock.wait(timeout=2), b"")[1]

    mock_client = MagicMock()
    mock_client.exec_command.return_value = (None, mock_stdout, mock_stderr)

    with pytest.raises(TimeoutError, match="ssh read timed out"):
        provider._exec(mock_client, "sleep 10", timeout=5)
    mock_channel.close.assert_called_once()


@patch("blockquant.providers.runpod.provider._ensure_paramiko")
@patch("blockquant.providers.runpod.provider._ensure_runpod")
def test_run_pipeline_stages_blockquant_runner_package(mock_ensure_rp, mock_ensure_pk, mock_ssh_key):
    provider, _ = _make_pipeline_provider_and_client(
        mock_ensure_rp, mock_ensure_pk, mock_ssh_key
    )
    uploaded: dict[str, bytes] = {}
    with patch.object(
        provider,
        "_upload_bytes",
        side_effect=lambda i, d, path, mode=None: uploaded.__setitem__(path, d),
    ):
        provider.run_pipeline(
            instance_id="pod-abc123",
            model_id="qwen/Qwen3-8B",
            format="exl3",
            variants=["4.0"],
            hf_token="tok",
        )

    assert "/root/quant.py" in uploaded
    assert "/root/blockquant/__init__.py" in uploaded
    assert "/root/blockquant/cards.py" in uploaded
    assert "/root/blockquant/weights.py" in uploaded
    assert "/root/blockquant/card_template.md" in uploaded
    assert "/root/blockquant/runner/cli.py" in uploaded
    assert "/root/blockquant/runner/config.py" in uploaded


