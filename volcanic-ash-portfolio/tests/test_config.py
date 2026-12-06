import unittest
from ashsim.config import parse_yaml, validated, output_path


class ConfigTests(unittest.TestCase):
    def test_spec_subset_and_comments(self):
        cfg = validated(parse_yaml('case_name: small\ndomain:\n  i_range: [117, 217]\n'
                                  'wind:\n  mode: zero # comment\nparticles:\n'
                                  '  diameters_um: [62.5, 125]\n'))
        self.assertEqual(cfg['domain']['i_range'], [117, 217])
        self.assertEqual(cfg['particles']['diameters_um'], [62.5, 125])
        self.assertEqual(parse_yaml('case_name: "a#b"')['case_name'], 'a#b')

    def test_invalid_and_unsupported_are_rejected(self):
        for text in ['a: 1\na: 2', 'a:\n   b: 2', 'a: &anchor value', 'a: !tag value']:
            with self.assertRaises(ValueError):parse_yaml(text)
        for data in [{'duration_s':-1}, {'cfl':.9}, {'typo':1}, {'case_name':'../MSSG'},
                     {'domain':{'typo':1}}, {'diffusion':{'K_h':-1}}]:
            with self.assertRaises(ValueError):validated(data)

    def test_output_path_is_scoped(self):
        self.assertEqual(output_path('small').name, 'small')
