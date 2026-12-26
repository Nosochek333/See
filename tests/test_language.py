import unittest

from engine.language import RU, choose_language


class LanguageTests(unittest.TestCase):
    def test_application_language_is_always_russian(self):
        output = []
        language = choose_language(version="0.1.5", print_fn=output.append)
        self.assertEqual(language.code, "ru")
        self.assertTrue(any("русский" in line.lower() for line in output))
        self.assertFalse(any("English" in line for line in output))

    def test_russian_card_labels(self):
        self.assertEqual(RU.card_name("J", "S"), "Валет пик")
        self.assertEqual(RU.card_name("A", "H"), "Туз червей")
        self.assertEqual(RU.card_name("8", "C"), "8 крестей")


if __name__ == "__main__":
    unittest.main()
