import os
import pytest
from filelock import FileLock
from utils import *


@pytest.fixture(scope="session", autouse=True)
def configure_worker_port(request):
    worker_id = getattr(request.config, "workerinput", {}).get("workerid", "master")
    worker_num = 0 if worker_id == "master" else int(worker_id[2:])
    port_base = int(os.environ.get("LLAMA_SERVER_TEST_PORT_BASE", "8400"))
    os.environ["PORT"] = str(port_base + worker_num * 10)


@pytest.fixture(scope="module", autouse=True)
def stop_shared_server_after_each_module():
    yield
    stop_shared_server()


# opt-in: mark a module with reuse_server to share one server between tests of the same config
# opt-out: mark a test with fresh_server if it changes server state or needs a cold server
@pytest.fixture(autouse=True)
def set_server_reuse(request):
    ServerProcess.reuse = request.node.get_closest_marker("reuse_server") is not None and request.node.get_closest_marker("fresh_server") is None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    # the shared server may be in a bad state after a failure
    if outcome.get_result().failed:
        stop_shared_server()


# ref: https://stackoverflow.com/questions/22627659/run-code-before-and-after-each-test-in-py-test
@pytest.fixture(autouse=True)
def stop_server_after_each_test():
    # do nothing before each test
    yield
    # stop all servers after each test
    instances = set(
        server_instances
    )  # copy the set to prevent 'Set changed size during iteration'
    for server in instances:
        server.stop()


@pytest.fixture(scope="session", autouse=True)
def load_server_presets(configure_worker_port, tmp_path_factory):
    # this will be run once per test session, before any tests

    # LLAMA_TESTS_SKIP_LOAD_ALL=1: the model cache is already warm (LLAMA_CACHE points at it). load_all() starts
    # and stops every preset back-to-back on one port; under a loaded box the next bind lands before the previous
    # process has let the port go, the fixture errors, and every test of that worker errors at setup with
    # "Server process died" - 367 of 425 verdicts in one run, none of them about the code under test.
    if os.environ.get("LLAMA_TESTS_SKIP_LOAD_ALL") == "1":
        return

    # serialize model downloads across parallel workers.
    root_tmp_dir = tmp_path_factory.getbasetemp().parent
    with FileLock(str(root_tmp_dir / "load_all.lock")):
        ServerPreset.load_all()


@pytest.fixture(autouse=True)
def remove_test_tmpdirs():
    """server logs and other temp dirs a test took through utils.take_tmpdir()/server_log_path() go after
    the test; a log past SERVER_LOG_CAP fails it - a server that wrote that much was spinning"""
    yield
    from utils import cleanup_test_tmpdirs, SERVER_LOG_CAP
    oversized = cleanup_test_tmpdirs()
    assert not oversized, f"server log(s) past {SERVER_LOG_CAP >> 20} MiB - a spinning server: {oversized}"
