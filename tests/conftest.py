import pytest

from churn.data import load_customers, split_customers
from churn.model import load_model


@pytest.fixture(scope="session")
def customers():
    return load_customers()


@pytest.fixture(scope="session")
def split(customers):
    return split_customers(customers)


@pytest.fixture(scope="session")
def model():
    return load_model()
