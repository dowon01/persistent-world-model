"""shape / smoke 테스트. pytest tests/ (GPU 없어도 동작, 수십 초)"""
import sys
import pathlib

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.env import CrafterEnv, A, in_view, world_to_tile  # noqa: E402
from src.models.interface import CopyLastFrame  # noqa: E402
from src.models.unet import FrameContextModel, UNet  # noqa: E402
from src.rollout import rollout  # noqa: E402
from src.tiles import TileClassifier, view_ground_truth  # noqa: E402


def test_env_geometry_and_daylight():
  env = CrafterEnv(seed=0)
  obs = env.reset()
  assert obs.shape == (72, 72, 3)
  for _ in range(400):
    env.step(A['noop'])
  assert env._world.daylight == 1.0
  p = env.player_pos
  assert in_view(p, p + [4, 3]) and not in_view(p, p + [5, 0]) and not in_view(p, p + [0, 4])
  assert tuple(world_to_tile(p, p)) == (4, 3)


def test_template_matching_exact_on_real_frames():
  env = CrafterEnv(seed=1)
  clf = TileClassifier(env)
  obs = env.reset()
  rng = np.random.default_rng(0)
  for _ in range(50):
    obs, *_ = env.step(int(rng.integers(1, 5)))
  s = env.state()
  gt, mask = view_ground_truth(s['material'], s['semantic'], s['player_pos'])
  pred, dist = clf.classify_frame(obs)
  assert (pred == gt)[mask].all()
  assert dist[mask].max() == 0


def test_unet_shapes_and_rollout():
  net = UNet(context=4, channels=(32, 32, 32, 32), blocks=1, cond_dim=32)
  x = torch.randn(2, 4, 3, 72, 72)
  a = torch.randint(0, 17, (2,))
  assert net(x, a).shape == (2, 3, 72, 72)
  assert net(x, a, sigma=torch.ones(2)).shape == (2, 3, 72, 72)  # Phase 2 자리
  model = FrameContextModel(net)
  out = rollout(model, x[:, :1], torch.randint(0, 17, (2, 3)))  # 이미지 1장 시작도 동작
  assert out.shape == (2, 3, 3, 72, 72)
  b0 = rollout(CopyLastFrame(), x, torch.zeros(2, 3, dtype=torch.long))
  assert torch.equal(b0[:, -1], x[:, -1])


def test_scenario_generation():
  from src.scenarios import generate
  sc = None
  for i in range(20):
    sc, why = generate(('place_stone', 8, i, 4))
    if sc is not None:
      break
  assert sc is not None
  pos, tile = sc['player_pos'], sc['tile']
  vis = np.array([in_view(q, tile) for q in pos])
  assert (~vis[sc['change_idx']:]).sum() == 8
  assert np.array_equal(pos[sc['final_idx']], pos[sc['change_idx']])
  assert len(sc['frames']) == len(sc['actions']) + 1


def test_memory_align_and_model():
  from src.models.memory import align, make_condition, FrameMemory
  from src.models.memory_model import MemoryWorldModel, estimate_move
  env = CrafterEnv(seed=2)
  f0 = env.reset()
  f1, *_ = env.step(A['move_right'])
  t = lambda f: torch.from_numpy(f).permute(2, 0, 1)[None].float() / 127.5 - 1  # noqa: E731
  x0, x1 = t(f0), t(f1)
  # 실제로 한 칸 이동했다면, 정렬한 f0은 f1과 (마스크 영역에서) 거의 같아야 한다
  p0 = torch.tensor([[0, 0]])
  moved = estimate_move(x0, x1, torch.tensor([A['move_right']]))
  aligned, mask = align(x0, p0, p0 + moved)
  err = (((aligned - x1) ** 2) * mask).sum() / mask.sum() / 3
  assert err < 0.02
  for mode, ch in [('aligned', 5), ('raw', 7)]:
    c = make_condition(mode, x0, p0, p0 + moved, torch.tensor([1.0]), torch.tensor([True]))
    assert c.shape == (1, ch, 72, 72)
    net = UNet(context=4, channels=(32, 32, 32, 32), blocks=1, cond_dim=32, extra_in=ch)
    m = MemoryWorldModel(net, mode)
    out = rollout(m, torch.cat([x0, x1])[None].repeat(2, 3, 1, 1, 1)[:, :6], torch.randint(0, 17, (2, 5)))
    assert out.shape == (2, 5, 3, 72, 72)


def test_diffusion_denoiser():
  from src.models.diffusion import EDMDenoiser
  from src.models.memory_model import MemoryWorldModel
  d = EDMDenoiser(UNet(context=4, channels=(32, 32, 32, 32), blocks=1, cond_dim=32, extra_in=3))
  x = torch.rand(2, 4, 3, 72, 72) * 2 - 1
  a = torch.randint(0, 17, (2,))
  assert d.loss(x, a, x[:, -1]).ndim == 0
  s = d.sigmas(torch.device('cpu'))
  assert len(s) == d.steps + 1 and s[-1] == 0 and abs(float(s[0]) - 5.0) < 1e-3
  assert rollout(FrameContextModel(d.eval()), x, torch.randint(0, 17, (2, 3))).shape == (2, 3, 3, 72, 72)
  dm = EDMDenoiser(UNet(context=4, channels=(32, 32, 32, 32), blocks=1, cond_dim=32, extra_in=3 + 5))
  assert rollout(MemoryWorldModel(dm.eval(), 'aligned'), torch.cat([x, x], 1), torch.randint(0, 17, (2, 3))).shape == (2, 3, 3, 72, 72)


def test_tile_memory_composite():
  from src.models.memory import AGE_SCALE, FrameMemory, make_condition
  from src.env import TILE, VIEW
  hx, hy = VIEW[0] // 2, VIEW[1] // 2
  # 프레임 한 장이면 aligned 입력과 같다 (나이 포함)
  f = torch.rand(2, 3, 72, 72)
  p, q = torch.tensor([[0, 0], [3, -2]]), torch.tensor([[1, 1], [3, -1]])
  m = FrameMemory('aligned', exclude_last=0, rule='tile')
  m.write(f, p)
  want = make_condition('aligned', f, p, q, torch.ones(2), torch.ones(2, dtype=torch.bool))
  assert torch.allclose(m.read(q), want)
  # 두 장이면 칸마다 더 최근 프레임. 최근 프레임의 플레이어 칸만 옛 프레임에서, 어디에도 없으면 mask 0
  old, new = torch.full((1, 3, 72, 72), 0.1), torch.full((1, 3, 72, 72), 0.2)
  m = FrameMemory('aligned', exclude_last=0, rule='tile')
  m.write(old, torch.tensor([[0, 0]]))
  m.write(new, torch.tensor([[2, 0]]))
  e = m.read(torch.tensor([[2, 0]]))[0]
  at = lambda c, x, y: e[c, y * TILE, x * TILE].item()  # noqa: E731
  assert abs(at(0, hx + 1, hy) - 0.2) < 1e-6 and abs(at(4, hx + 1, hy) - 1 / AGE_SCALE) < 1e-6
  assert abs(at(0, hx, hy) - 0.1) < 1e-6 and abs(at(4, hx, hy) - 2 / AGE_SCALE) < 1e-6
  assert all(at(3, x, y) == 1 for x in range(VIEW[0]) for y in range(VIEW[1]))
  e = m.read(torch.tensor([[3, 0]]))[0]
  assert at(3, VIEW[0] - 1, hy) == 0 and e[3, VIEW[1] * TILE:].sum() == 0  # 처음 보는 줄, 인벤토리 줄


def test_tile_all_memory_uses_recent_frames_with_clamped_age():
  from src.models.memory import AGE_SCALE, FrameMemory
  from src.env import TILE, VIEW
  m = FrameMemory('aligned', exclude_last=4, rule='tile_all')
  m.write(torch.full((1, 3, 72, 72), 0.1), torch.tensor([[1, 0]]))
  m.write(torch.full((1, 3, 72, 72), 0.2), torch.tensor([[0, 0]]))
  e = m.read(torch.tensor([[0, 0]]))[0]
  x, y = VIEW[0] // 2 + 1, VIEW[1] // 2
  assert abs(e[0, y * TILE, x * TILE].item() - 0.2) < 1e-6   # 최근 프레임도 검색
  assert abs(e[4, y * TILE, x * TILE].item() - 5 / AGE_SCALE) < 1e-6  # 나이는 5로 제한
