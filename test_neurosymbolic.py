import json
import unittest

from neurosymbolic import iterate, verify

GOOD = {"variables": ["x", "y"], "lhs": [[1, [2, 1]]],
        "differentiate": ["x"], "rhs": [[2, [1, 1]]]}
BAD = dict(GOOD, rhs=[[1, [1, 1]]])


class Tests(unittest.TestCase):
    def test_exact_identity(self):
        self.assertEqual(verify(GOOD)["status"], "identity")

    def test_counterexample(self):
        result = verify(BAD)
        self.assertEqual(result["status"], "refuted")
        self.assertNotEqual(result["counterexample"]["residual"], "0")

    def test_feedback_and_retry(self):
        responses = iter([json.dumps(BAD), json.dumps(GOOD)])
        def propose(schema, context):
            if "refuted" in context:
                self.assertIn("counterexample", context)
            return next(responses)
        report = iterate(propose, "Differentiate x squared times y")
        self.assertEqual(report["status"], "identity")
        self.assertEqual(len(report["attempts"]), 2)

    def test_invalid_and_bounded(self):
        report = iterate(lambda *_: '{"code":"print(1)"}', "test", 2)
        self.assertEqual(report["status"], "invalid")
        self.assertEqual(len(report["attempts"]), 2)
        with self.assertRaises(ValueError):
            verify(dict(GOOD, lhs=[[True, [2, 1]]]))

    def test_optional_z3(self):
        result = verify(GOOD, use_z3=True)
        if result["z3"]["status"] == "unavailable":
            self.skipTest("z3 not installed")
        self.assertEqual(result["z3"]["status"], "unsat")
        self.assertEqual(verify(BAD, use_z3=True)["z3"]["status"], "sat")

    def test_optional_jax(self):
        result = verify(GOOD, use_jax=True)
        if result["jax"]["status"] == "unavailable":
            self.skipTest("jax not installed")
        self.assertEqual(result["jax"]["status"], "pass")
        self.assertEqual(verify(BAD, use_jax=True)["jax"]["status"], "fail")


if __name__ == "__main__":
    unittest.main()
