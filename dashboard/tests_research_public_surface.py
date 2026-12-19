"""Public research views preserve evidence while keeping operator errors private."""
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dashboard import research_views as views


class ResearchPublicSurface(unittest.TestCase):
    def test_scientific_check_whitelist_excludes_raw_operator_receipts(self):
        quality={'profile':'captured_requests_preview_v1','status':'passed',
            'daily_difference_rows':210,'source_vintage_certified':False,
            'primary_promoted':False,'warnings':['Early captures can undercount demand.'],
            'reference_checks':{'same_rows':True},
            'sources':{'path':'/home/ubuntu/6893/data/raw'},
            'code':{'path':'/opt/6893/model.py'},
            'source_quality_preserved':{'operator_path':'/home/ubuntu/private.json'}}
        original=json.dumps(quality,sort_keys=True)
        with patch.dict(os.environ,{'RADAR_PUBLIC_SITE':'1'}):
            shown=views.native_check_summary(quality)
        self.assertEqual(shown['daily_difference_rows'],210)
        self.assertFalse(shown['source_vintage_certified'])
        self.assertFalse(shown['primary_promoted'])
        self.assertEqual(shown['reference_checks'],{'same_rows':True})
        self.assertEqual(shown['warnings'],quality['warnings'])
        self.assertNotIn('/home/',json.dumps(shown))
        self.assertEqual(json.dumps(quality,sort_keys=True),original)

    def test_public_read_failure_keeps_warning_but_not_operator_path(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch.dict(os.environ,{'RADAR_PUBLIC_SITE':'1'}), \
                patch.object(views,'load_research_bundle',side_effect=ValueError('/home/ubuntu/private/file.json')), \
                patch.object(views.st,'warning') as warning, \
                patch.object(views.st,'expander') as expander, \
                patch.object(views.st,'text') as text:
            self.assertIsNone(views._read_lab(temporary,None))
            warning.assert_called_once()
            self.assertIn('failed verification',warning.call_args.args[0])
            expander.assert_not_called()
            text.assert_not_called()

    def test_private_read_failure_retains_operator_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch.dict(os.environ,{'RADAR_PUBLIC_SITE':''}), \
                patch.object(views,'load_research_bundle',side_effect=ValueError('/home/ubuntu/private/file.json')), \
                patch.object(views.st,'warning'), \
                patch.object(views.st,'expander',return_value=nullcontext()), \
                patch.object(views.st,'text') as text:
            views._read_lab(temporary,None)
            self.assertIn('/home/ubuntu/private/file.json',text.call_args.args[0])

    def test_public_refresh_failure_reports_attention_without_raw_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'research').mkdir()
            checked=datetime.now(timezone.utc).isoformat()
            (root/'state.json').write_text(json.dumps({'last_checked_at':checked,
                'last_validated_at':checked,'native_error':'/home/ubuntu/private/model.py failed',
                'last_error':'operator@example.com private path'}))
            with patch.dict(os.environ,{'RADAR_PUBLIC_SITE':'1'}), \
                    patch.object(views.st,'expander',return_value=nullcontext()), \
                    patch.object(views.st,'write') as write, \
                    patch.object(views.st,'json') as dump, \
                    patch.object(views.st,'caption') as caption, \
                    patch.object(views.st,'info') as info:
                views.research_monitoring(root/'research')
            self.assertIn('Needs attention',write.call_args.args[0])
            dump.assert_not_called()
            self.assertTrue(info.called)
            text=' '.join(str(call) for call in caption.call_args_list+write.call_args_list+info.call_args_list)
            self.assertNotIn('/home/ubuntu/',text)
            self.assertNotIn('operator@example.com',text)
            self.assertIn('last verified',text.lower())


if __name__=='__main__':
    unittest.main()
