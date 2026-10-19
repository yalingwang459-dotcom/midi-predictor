import unittest
from training.aria_backend import region_notes
from training.desktop_service import prepare_request
from training.tests.test_desktop_service import request

class AriaRegionTests(unittest.TestCase):
    def test_region_uses_only_generated_onsets_and_clips_at_requested_end(self):
        source=[dict(pitch=60,start_beat=3,duration_beats=1,velocity=80),dict(pitch=67,start_beat=4,duration_beats=1,velocity=80),dict(pitch=64,start_beat=7.5,duration_beats=2,velocity=80),dict(pitch=72,start_beat=8,duration_beats=1,velocity=80)]
        result=region_notes(source,4,8)
        self.assertEqual([n['pitch'] for n in result],[67,64])
        self.assertEqual(result[1]['duration_beats'],.5)
        self.assertEqual(source[2]['duration_beats'],2)
    def test_empty_and_same_pitch_overlaps_are_rejected(self):
        with self.assertRaises(ValueError): region_notes([],4,8)
        notes=[dict(pitch=60,start_beat=t,duration_beats=1,velocity=80) for t in [4,4.5]]
        with self.assertRaises(ValueError): region_notes(notes,4,8)
    def test_piano_backend_excludes_other_context_explicitly(self):
        result=prepare_request(request(),solo=True)
        self.assertEqual(result['track_ids'],['lead'])

class AriaDownloadTests(unittest.TestCase):
    def test_uses_verified_public_generation_file_and_pinned_revision(self):
        import tempfile
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from training import aria_backend as module
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fixture.safetensors';path.write_bytes(b'protocol fixture, not weights')
            hub=SimpleNamespace(hf_hub_url=Mock(return_value='metadata-url'),
                get_hf_file_metadata=Mock(return_value=SimpleNamespace(etag=module.ARIA_SHA256,size=module.ARIA_BYTES)),
                hf_hub_download=Mock(return_value=str(path)))
            with patch.dict(sys.modules,{'huggingface_hub':hub}), patch.object(module,'hash_file',return_value=module.ARIA_SHA256):
                result=module.download_checkpoint(folder)
            self.assertEqual(result,(str(path),module.ARIA_REVISION))
            hub.hf_hub_url.assert_called_once_with('loubb/aria-medium-base','model-gen.safetensors',revision=module.ARIA_REVISION)
            hub.hf_hub_download.assert_called_once_with('loubb/aria-medium-base','model-gen.safetensors',revision=module.ARIA_REVISION,cache_dir=folder)
    def test_changed_metadata_is_rejected_before_any_weight_download(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from training import aria_backend as module
        hub=SimpleNamespace(hf_hub_url=Mock(return_value='metadata-url'),
            get_hf_file_metadata=Mock(return_value=SimpleNamespace(etag='f'*64,size=module.ARIA_BYTES)),
            hf_hub_download=Mock())
        with patch.dict(sys.modules,{'huggingface_hub':hub}):
            with self.assertRaisesRegex(ValueError,'已核实版本'):
                module.download_checkpoint('/tmp/unused-cache')
        hub.hf_hub_download.assert_not_called()
