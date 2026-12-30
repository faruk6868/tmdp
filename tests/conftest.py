import pytest

from tmdp.data.synthetic import make_attributes


@pytest.fixture(scope="session")
def attributes():
    return make_attributes(6_000, dependence=0.3, seed=0)
