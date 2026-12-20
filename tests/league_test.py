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
