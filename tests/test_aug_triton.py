"""Fused Triton augmentation == to_slots + cnn.augment with the same random draws and no noise."""
import unittest
import torch
from centigraph.aug_triton import augment_slots, slot_sources
from centigraph.pretrain_image_encoder import to_slots


def reference(x, slots, n, d):
    z = to_slots(x, slots, n)
    b, c, s, _ = z.shape
    z = torch.where(d['fh'].bool().view(b, 1, 1, 1), z.flip(-1), z)
    z = torch.where(d['fv'].bool().view(b, 1, 1, 1), z.flip(-2), z)
    z = torch.rot90(z, d['k'], dims=(-2, -1))
    z = z * d['keep'].to(z.dtype).view(b, c, 1, 1)
    ar = torch.arange(s, device=z.device); rows, cols = ar.view(1, s, 1), ar.view(1, 1, s)
    w, side = d['w'].view(b, 1, 1), d['side'].view(b, 1, 1)
    kill = ((side == 0) & (rows < w)) | ((side == 1) & (rows >= s - w)) | ((side == 2) & (cols < w)) | ((side == 3) & (cols >= s - w))
    return z.masked_fill(kill.unsqueeze(1), 0)


@unittest.skipUnless(torch.cuda.is_available(), 'needs a GPU')
class TestAugTriton(unittest.TestCase):
    def test_matches_reference(self):
        dev = torch.device('cuda')
        g = torch.Generator(device=dev).manual_seed(0)
        for s, slots in ((64, torch.tensor([3, 7, 7, 0, 151, 20, 20, 20])),                 # duplicates -> max
                         (256, torch.tensor([3, 7, 7, 0, 151, 20, 20, 20])),
                         (64, torch.tensor([5, 9, 9, 9, 9, 9, 9, 2, 9, 0]))):         # 7 > 4 duplicates (W=8)
            x = torch.randint(0, 256, (6, len(slots), s, s), dtype=torch.uint8, device=dev)
            src = slot_sources(slots.numpy(), 152).to(dev)
            for k in range(8):
                cg = torch.Generator().manual_seed(k)
                out, d = augment_slots(x, src, 152, g, cg, noise=False)
                ref = reference(x, slots.to(dev), 152, d)
                self.assertTrue(out.is_contiguous(memory_format=torch.channels_last))
                torch.testing.assert_close(out.float(), ref, atol=4e-3, rtol=0)   # bf16 rounding
        out, _ = augment_slots(x, src, 152, g, torch.Generator().manual_seed(0), noise=True)
        absent = out[:, 1].float()                                     # slot 1 has no source: pure noise
        self.assertAlmostEqual(absent.std().item(), 0.05, delta=0.005)


if __name__ == '__main__':
    unittest.main()
