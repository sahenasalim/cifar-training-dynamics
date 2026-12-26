import cifar
import trainkit


def test_packages_import():
    assert cifar.__name__ == "cifar"
    assert trainkit.__name__ == "trainkit"