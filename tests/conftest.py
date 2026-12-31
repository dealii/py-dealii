"""Options for the opt-in native pytest cases, with no runtime import."""


def pytest_addoption(parser):
    group = parser.getgroup("py-dealii native tests")
    group.addoption("--native-build-root", default="build/pytest-native",
                    help="Store per-suite CMake trees here (default: %(default)s).")
    group.addoption("--native-build-dir", action="append", default=[], metavar="SUITE=DIR",
                    help="Reuse a CMake directory for one native test suite.")
    group.addoption("--native-cmake-arg", action="append", default=[], metavar="ARG",
                    help="Forward one argument to CMake when configuring a native suite.")
    group.addoption("--native-build-timeout", type=int, default=1800, metavar="SECONDS",
                    help="Timeout for a native suite's configuration or build (default: %(default)s).")
    group.addoption("--native-test-timeout", type=int, default=180, metavar="SECONDS",
                    help="Timeout for each selected CTest case (default: %(default)s).")
    group.addoption("--native-allow-optional-skip", action="store_true",
                    help="Permit CTest's explicit skip for optional local Step-1 prerequisites.")
