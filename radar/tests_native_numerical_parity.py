"""Allow only explicitly bounded entropy aggregation roundoff, never data drift."""
import contextlib
import io
import json
import unittest

import numpy as np
import pandas as pd
from radar import native_preview_public as preview


class EntropyReferenceParity(unittest.TestCase):
    def compare(self,column,left,right):
        a=pd.DataFrame({'tool_id':['tool'],'week_start':['2026-11-02'],column:[left]})
        b=pd.DataFrame({'tool_id':['tool'],'week_start':['2026-11-02'],column:[right]})
        stream=io.StringIO()
        with contextlib.redirect_stderr(stream):result=preview.matrix_comparison(a,b,[column])
        return result,json.loads(stream.getvalue())

    def test_eight_ulp_entropy_bound_records_roundoff_without_changing_values(self):
        left=1.+8*np.spacing(1.);right=1.
        result,receipt=self.compare('dim__dl_version_entropy',left,right)
        self.assertEqual(result['different_cells'],0)
        self.assertEqual(receipt['accepted_cells'],1)
        self.assertEqual(receipt['maximum_absolute_difference'],left-right)
        self.assertEqual(left,1.+8*np.spacing(1.))

    def test_one_count_change_remains_a_difference(self):
        self.assertEqual(self.compare('dl_downloads',101,100)[0]['different_cells'],1)

    def test_entropy_change_of_one_e_minus_ten_fails(self):
        self.assertEqual(self.compare('dim__dl_version_entropy',1.+1e-10,1.)[0]['different_cells'],1)

    def test_ninth_ulp_fails(self):
        self.assertEqual(self.compare('dim__dl_version_entropy',1.+9*np.spacing(1.),1.)[0]['different_cells'],1)

    def test_nonentropy_one_e_minus_fifteen_fails(self):
        self.assertEqual(self.compare('dl_log_downloads',1e-15,0.)[0]['different_cells'],1)

    def test_target_one_e_minus_fifteen_fails(self):
        self.assertEqual(self.compare('target_log_growth',1e-15,0.)[0]['different_cells'],1)

    def test_unknown_entropy_named_column_is_not_allowlisted(self):
        self.assertEqual(self.compare('dim__unapproved_entropy',1e-15,0.)[0]['different_cells'],1)

    def test_nan_mask_mismatch_fails_even_for_entropy(self):
        self.assertEqual(self.compare('dim__dl_version_entropy',float('nan'),0.)[0]['different_cells'],1)

    def test_dtype_difference_is_not_hidden_by_numeric_conversion(self):
        with self.assertRaisesRegex(ValueError,'feature dtype differs'):
            self.compare('dl_downloads',100.,100)


if __name__=='__main__':unittest.main()
