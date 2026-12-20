"""CPU selfplay, independently verified PF2 outcomes, resume and mixed training."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

EXE = str(Path(sys.argv.pop(1)).resolve())


def run(*args, success=True):
    p = subprocess.run([EXE, *map(str, args)], capture_output=True, text=True, timeout=60)
    if success:
        assert p.returncode == 0, (p.stdout, p.stderr)
    else:
        assert p.returncode != 0, p.stdout
    return p.stdout + p.stderr


def verify_game(path, limit):
    previous = None
    records = []
    for line in path.read_text().splitlines():
        tag, n, game, outcome, ply, *tokens = line.split()
        assert tag == 'PF2'
        n, game, outcome, ply = map(int, (n, game, outcome, ply))
        h = list(map(int, tokens[:ply]))
        move, count, *pairs = map(int, tokens[ply:])
        assert len(pairs) == 2 * count
        assert move in pairs[::2] and move not in h
        assert len(set(h)) == ply
        assert 0 <= move < n*n
        assert previous is None or previous == h
        previous = h + [move]
        records.append((ply, outcome))
    assert records
    last = previous[-1]
    stones = set(previous[(len(previous)-1)%2::2])
    x, y = last % n, last // n
    won = False
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        length = 1
        for s in (-1, 1):
            for k in range(1, 5):
                a, b = x+s*k*dx, y+s*k*dy
                if not (0 <= a < n and 0 <= b < n and b*n+a in stones):
                    break
                length += 1
        won |= length >= 5
    assert won or len(previous) == limit
    for ply, outcome in records:
        expected = (1 if ply%2 == (len(previous)-1)%2 else -1) if won else (0 if len(previous) == n*n else 2)
        assert outcome == expected
    return len(records), won


class SelfplayTests(unittest.TestCase):
    def test_position_target_deterministic_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);teacher=root/'teacher.pf1';model=root/'first.pfx'
            teacher.write_text('PF1 15 2 112 113 2 114 100 111 50\n')
            run('train',teacher,model,1,.001)
            args=['selfplay','--model',model,'--positions',123,'--nodes',64,'--root-width',8,
                  '--depth',2,'--seed',11,'--max-games',100]
            out=root/'parallel';serial=root/'serial'
            log=run(*args,'--out',out,'--workers',4)
            files=sorted(out.glob('*.pf2'))
            rows=sum(verify_game(p,225)[0] for p in files)
            self.assertGreaterEqual(rows,123)
            self.assertIn(f'target 123 | overshoot {rows-123}',log)
            self.assertEqual([p.name for p in files],[f'game-{i:06}.pf2' for i in range(len(files))])
            before={p.name:p.read_bytes() for p in files}
            run(*args,'--out',serial,'--workers',1)
            self.assertEqual(before,{p.name:p.read_bytes() for p in serial.glob('*.pf2')})
            files[len(files)//2].unlink()
            log=run(*args,'--out',out,'--workers',2)
            self.assertIn(f'{len(files)-1} resumed',log)
            self.assertEqual(before,{p.name:p.read_bytes() for p in out.glob('*.pf2')})
            self.assertIn('manifest differs',run(*args,'--out',out,'--positions',124,success=False))
            run(*args,'--out',root/'conflict','--games',2,success=False)
            run(*args,'--out',root/'impossible','--max-games',1,'--max-ply',6,success=False)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            teacher, model = root/'teacher.pf1', root/'first.pfx'
            teacher.write_text('PF1 15 2 112 113 2 114 100 111 50\n'
                               'PF1 15 3 112 113 97 2 127 150 98 0\n')
            run('train', teacher, model, 2, 0.001)
            original = model.read_bytes()
            out, other = root/'games', root/'serial'
            opts = ['--model', model, '--games', 4, '--nodes', 64, '--root-width', 8,
                    '--depth', 2, '--opening-min', 2, '--opening-max', 4, '--seed', 7]
            log = run('selfplay', *opts, '--out', out, '--workers', 2)
            self.assertIn('Completed 4 games', log)
            files = sorted(out.glob('*.pf2'))
            self.assertEqual(len(files), 4)
            self.assertGreater(sum(verify_game(p, 225)[1] for p in files), 0)
            before = {p.name: p.read_bytes() for p in files}
            self.assertIn('4 resumed', run('selfplay', *opts, '--out', out, '--workers', 1))
            self.assertEqual(before, {p.name: p.read_bytes() for p in files})
            run('selfplay', *opts, '--out', other, '--workers', 1)
            self.assertEqual(before, {p.name: p.read_bytes() for p in other.glob('*.pf2')})
            self.assertIn('manifest differs', run('selfplay', *opts, '--out', out, '--seed', 9, success=False))
            cap = root/'capped'
            run('selfplay', *opts, '--out', cap, '--workers', 2, '--max-ply', 6)
            for p in cap.glob('*.pf2'):
                self.assertFalse(verify_game(p, 6)[1])
                self.assertTrue(all(line.split()[3] == '2' for line in p.read_text().splitlines()))
            candidate = root/'candidate.pfx'
            log = run('train-mixed', '--teacher', teacher, '--selfplay', out, '--init', model,
                      '--out', candidate, '--teacher-ratio', .5, '--rows', 40, '--epochs', 2)
            self.assertEqual(log.count('teacher_rows 20 selfplay_rows 20 terminal_target_rows 20'), 2)
            self.assertEqual(model.read_bytes(), original)
            self.assertEqual(len(candidate.read_bytes()), len(original))
            self.assertNotEqual(candidate.read_bytes(), original)
            self.assertIn('refusing to overwrite', run('train-mixed', '--teacher', teacher, '--selfplay',
                          out, '--init', model, '--out', model, success=False))
            # Detect a corrupted completed shard rather than silently using it.
            lines = files[0].read_text().splitlines()
            fields = lines[0].split(); fields[3] = '2'; lines[0] = ' '.join(fields)
            files[0].write_text('\n'.join(lines)+'\n')
            self.assertIn('inconsistent PF2 terminal result', run('selfplay', *opts, '--out', out,
                                                                '--workers', 1, success=False))


if __name__ == '__main__':
    unittest.main()
