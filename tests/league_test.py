"""Independent arena result verification and resumable curriculum integration."""
import sys
import subprocess
from pathlib import Path
import tempfile
import unittest

EXE = str(Path(sys.argv.pop(1)).resolve())

def run(*args, code=0):
    p = subprocess.run([EXE, *map(str,args)], text=True, capture_output=True, timeout=120)
    assert p.returncode == code, (p.returncode,p.stdout,p.stderr)
    return p.stdout+p.stderr

def verify_pair(path):
    header, black, white = path.read_text().splitlines()
    assert header.startswith("PFPAIR1 ")
    scores = []
    histories = []
    for index,line in enumerate((black,white)):
        winner, size, *moves = map(int,line.split())
        assert len(moves)==size==len(set(moves))
        assert all(0<=m<225 for m in moves)
        board={}
        actual=0
        for k,m in enumerate(moves):
            assert actual==0
            side=k%2+1;board[m]=side;x,y=m%15,m//15
            for dx,dy in ((0,1),(1,0),(1,1),(1,-1)):
                count=1
                for d in (-1,1):
                    for step in range(1,5):
                        X,Y=x+d*step*dx,y+d*step*dy
                        if not (0<=X<15 and 0<=Y<15 and board.get(Y*15+X)==side):break
                        count+=1
                if count>=5:actual=side
        assert actual==winner and (winner or size==225)
        scores.append(0.5 if not winner else int(winner==index+1))
        histories.append(moves)
    assert histories[0][:4]==histories[1][:4]
    return sum(scores)

class League(unittest.TestCase):
    def test_dual_promotion_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);teacher=root/'teacher.pf1';initial=root/'first.pfx'
            teacher.write_text('PF1 15 2 112 113 2 114 100 111 50\nPF1 15 3 112 113 97 2 127 150 98 0\n')
            run('train',teacher,initial,1,.001)
            original=initial.read_bytes()
            common=['loop','--init',initial,'--teacher',teacher,'--generations',2,
                    '--selfplay-positions',40,'--selfplay-positions-step',20,'--rows',40,'--rows-step',20,
                    '--arena-games',4,'--retry-games',4,'--nodes',64,'--arena-nodes',64,'--root-width',8,
                    '--depth',2,'--workers',2,'--epochs',1,'--lr',0,'--policy-lr',0,
                    '--start-teacher',.85,'--end-teacher',.70,'--architecture','x2','--freeze-base',1,
                    '--validation-ratio',0,'--promotion','dual','--champion-every',1]
            dest=root/'dual';args=[*common,'--out',dest]
            s=run(*args,'--stop-after',1)
            # A zero-residual PFX2 is mathematically equal to its PFX1 base.
            # First accept it into the latest lineage at 50%, but fail the .55
            # official gate, preserving the distinct PFX1 champion.
            self.assertIn('latest_accepted true | promoted false | rollback false',s)
            self.assertIn('Independent official champion evaluation',s)
            g1=dest/'gen001';g2=dest/'gen002'
            latest=(g1/'latest.pfx').read_bytes()
            self.assertEqual(latest[:4],b'PFX2')
            self.assertEqual(latest,(g1/'candidate.pfx').read_bytes())
            self.assertEqual((g1/'champion.pfx').read_bytes(),original)
            self.assertEqual((dest/'latest.pfx').read_bytes(),latest)
            self.assertEqual((dest/'champion.pfx').read_bytes(),original)
            # Missing convenience aliases are repaired on resume, while the
            # immutable generation files and the complete marker are not changed.
            (dest/'latest.pfx').write_bytes(original)
            (dest/'champion.pfx').unlink()
            checkpoint=(g1/'complete.txt').read_bytes()
            # Emulate interruption before publishing the generation checkpoint:
            # one official-arena pair is lost, then restored deterministically.
            lost=next((g1/'arena_champion').glob('*.pfa'));pair=lost.read_bytes();lost.unlink()
            (g1/'complete.txt').unlink()
            self.assertIn('Reusing completed candidate',run(*args,'--stop-after',1,'--workers',1))
            self.assertEqual(lost.read_bytes(),pair)
            self.assertEqual((g1/'complete.txt').read_bytes(),checkpoint)
            s=run(*args,'--workers',1)
            self.assertIn('Gen 1 already complete',s)
            self.assertIn('Generation 2/2 | teacher 0.699',s)
            self.assertEqual((g1/'complete.txt').read_bytes(),checkpoint)
            self.assertEqual((dest/'latest.pfx').read_bytes(),(g2/'latest.pfx').read_bytes())
            self.assertEqual((dest/'champion.pfx').read_bytes(),original)
            self.assertEqual((g2/'candidate.pfx').read_bytes(),latest)
            self.assertEqual((g2/'champion.pfx').read_bytes(),original)
            # Gen2 selfplay must bind the latest model, not the official model.
            def fnv(blob):
                h=14695981039346656037
                for x in blob:h=((h^x)*1099511628211)&((1<<64)-1)
                return h
            self.assertIn(f'model_fingerprint {fnv(latest):x}',(g2/'selfplay'/'manifest.txt').read_text())
            self.assertIn('Gen 2 already complete',run(*args))
            run(*args,'--champion-every',2,code=1)
            run(*args,'--retry-games',3,code=1)
            # Force the borderline branch with a .51 latest threshold: an
            # exactly equal model scores 50% twice and must NOT be retained.
            border=root/'border'
            s=run(*common,'--out',border,'--latest-threshold',.51,'--stop-after',1)
            self.assertIn('Borderline candidate: independent paired retry',s)
            self.assertIn('Latest pooled score 0.5',s)
            self.assertIn('latest_accepted false | promoted false | rollback false',s)
            self.assertEqual((border/'latest.pfx').read_bytes(),original)
            self.assertTrue((border/'gen001'/'arena_retry'/'summary.txt').exists())
            primary=(border/'gen001'/'arena'/'manifest.txt').read_text().split()
            retry=(border/'gen001'/'arena_retry'/'manifest.txt').read_text().split()
            self.assertNotEqual(primary[-2],retry[-2])
            self.assertIn('Gen 1 already complete',run(*common,'--out',border,'--latest-threshold',.51,'--stop-after',1))
            # With a deliberately lowered official threshold, same-base
            # head-to-head is sufficient and no redundant anchor is needed.
            direct=root/'direct'
            s=run(*common,'--out',direct,'--threshold',.5,'--stop-after',1)
            self.assertIn('latest_accepted true | promoted true | rollback false',s)
            self.assertEqual((direct/'champion.pfx').read_bytes(),(direct/'latest.pfx').read_bytes())
            self.assertFalse((direct/'gen001'/'arena_champion').exists())
            # Corrupted completed summaries and altered checkpoints fail closed.
            summary=g2/'arena_champion'/'summary.txt';saved=summary.read_text()
            summary.write_text(saved+'tampered\n')
            run(*args,code=1)
            summary.write_text(saved)
            self.assertIn('Gen 2 already complete',run(*args))
            self.assertEqual(initial.read_bytes(),original)

    def test_arena_and_loop(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);teacher=root/'teacher.pf1';initial=root/'first.pfx'
            teacher.write_text('PF1 15 2 112 113 2 114 100 111 50\nPF1 15 3 112 113 97 2 127 150 98 0\n')
            run('train',teacher,initial,2,.001);original=initial.read_bytes()
            base=['arena','--champion',initial,'--candidate',initial,'--games',8,'--nodes',64,
                  '--root-width',8,'--depth',2,'--opening-min',4,'--opening-max',4,'--seed',9]
            a,b=root/'arena',root/'serial'
            s=run(*base,'--out',a,'--workers',3)
            self.assertIn('score 0.500000',s);self.assertIn('promote false',s)
            self.assertEqual(sum(verify_pair(p) for p in a.glob('*.pfa')),4)
            run(*base,'--out',b,'--workers',1)
            self.assertEqual({p.name:p.read_bytes() for p in a.glob('*.pfa')},
                             {p.name:p.read_bytes() for p in b.glob('*.pfa')})
            # Resume after a pair and summary were lost.
            lost=sorted(a.glob('*.pfa'))[-1];data=lost.read_bytes();lost.unlink()
            (a/'summary.txt').unlink()
            run(*base,'--out',a,'--workers',2);self.assertEqual(lost.read_bytes(),data)
            promoted=root/'promoted.pfx'
            promote=['promote','--champion',initial,'--candidate',initial,'--arena',a,'--out',promoted]
            run(*promote,code=2);self.assertFalse(promoted.exists())
            passed=root/'pass'
            run(*base,'--out',passed,'--threshold',.5)
            run('promote','--champion',initial,'--candidate',initial,'--arena',passed,'--out',promoted)
            self.assertEqual(promoted.read_bytes(),original)
            run('promote','--champion',initial,'--candidate',initial,'--arena',passed,'--out',promoted,code=1)
            # Refuse malformed game, even if summary says pass.
            f=sorted(passed.glob('*.pfa'))[0];old=f.read_text();f.write_text(old+'invalid\n')
            run('promote','--champion',initial,'--candidate',initial,'--arena',passed,'--out',root/'bad.pfx',code=1)
            dest=root/'loop'
            cmd=['loop','--init',initial,'--teacher',teacher,'--out',dest,'--generations',2,
                 '--games',4,'--arena-games',4,'--nodes',64,'--arena-nodes',64,'--root-width',8,
                 '--depth',2,'--workers',2,'--rows',40,'--epochs',1,'--start-teacher',.85,'--end-teacher',0,'--schedule','generations']
            s=run(*cmd,'--stop-after',1);self.assertIn('teacher_rows 34 selfplay_rows 6',s)
            first=dest/'gen001'/'champion.pfx';saved=first.read_bytes()
            s=run(*cmd);self.assertIn('Gen 1 already complete',s);self.assertIn('teacher_rows 0 selfplay_rows 40',s)
            self.assertTrue((dest/'champion.pfx').is_file());self.assertEqual(first.read_bytes(),saved)
            self.assertIn('Gen 2 already complete',run(*cmd))
            self.assertEqual(initial.read_bytes(),original)
            run(*cmd,'--nodes',128,code=1)

if __name__=='__main__':unittest.main()
