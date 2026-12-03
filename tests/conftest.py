import pytest

from oa_progression.synthetic import write_synthetic_dataset


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """Synthetic files with the same layout as the IMI APPROACH data (random values)."""
    return write_synthetic_dataset(tmp_path_factory.mktemp("synthetic-data"))
