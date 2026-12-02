"""Opt-in checks for the isolated installed-wheel test environment."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--installed-core",
        action="store_true",
        help="Require an installed wheel outside the checkout and no processing libraries.",
    )


@pytest.fixture
def installed_wheel_environment(request):
    if not request.config.getoption("--installed-core"):
        pytest.skip("installed-wheel environment check; enable with --installed-core")
