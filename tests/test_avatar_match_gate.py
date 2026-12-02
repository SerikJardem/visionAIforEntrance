import unittest

from app.main import should_update_avatar


class AvatarMatchGateTest(unittest.TestCase):
    def test_create_always_allowed(self) -> None:
        self.assertTrue(should_update_avatar("create", None))
        self.assertTrue(should_update_avatar("create", 0.1))

    def test_weak_match_blocked(self) -> None:
        self.assertFalse(should_update_avatar("match", 0.40, min_sim=0.60))
        self.assertFalse(should_update_avatar("match", 0.59, min_sim=0.60))
        self.assertFalse(should_update_avatar("match", None, min_sim=0.60))

    def test_strong_match_allowed(self) -> None:
        self.assertTrue(should_update_avatar("match", 0.60, min_sim=0.60))
        self.assertTrue(should_update_avatar("match", 0.81, min_sim=0.60))


if __name__ == "__main__":
    unittest.main()
