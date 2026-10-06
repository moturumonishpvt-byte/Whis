import unittest
from unittest.mock import patch

from app.main import main


class TestCoreStartup(unittest.TestCase):
    def test_app_startup(self):
        with patch("app.ui.window.MainWindow") as window:
            main()
        window.assert_called_once_with()
        window.return_value.run.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
