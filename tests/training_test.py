"""Trainer integration: split/replay quotas, read-only validation, reanalysis, resume."""
import subprocess, sys, tempfile, unittest, re
from pathlib import Path
EXE = str(Path(sys.argv.pop(1)).resolve())

def run(*args, code=0):
    p=subprocess.run([EXE,*map(str,args)],capture_output=True,text=True,timeout=120)
    assert p.returncode==code,(p.returncode,p.stdout,p.stderr)
    return p.stdout+p.stderr

def fields(line):
    x=line.split()
    ply=int(x[4]);prefix=x[:6+ply]
    count=int(x[6+ply]);pairs=list(map(int,x[7+ply:]))
    assert len(pairs)==2*count and int(prefix[-1]) in pairs[::2]
    return tuple(prefix),pairs

class Training(unittest.TestCase):
    def test_replay_reanalysis_and_adaptive(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);teacher=root/'teacher';teacher.mkdir();init=root/'first.pfx'
            for i in range(20):
                (teacher/f'shard-{i:04}.pf1').write_text(f'PF1 15 2 112 {i} 2 114 400 111 100\n')
            run('train',teacher,init,1,.001)
            raw=init.read_bytes();data=root/'data';old=root/'older'
            common=['selfplay','--model',init,'--games',12,'--workers',2,'--nodes',64,'--root-width',8,'--depth',2]
            run(*common,'--out',data,'--seed',1);run(*common,'--out',old,'--seed',2)
            candidate=root/'candidate.pfx'
            args=['train-mixed','--init',init,'--teacher',teacher,'--selfplay',data,'--replay',old,
                  '--teacher-ratio',.5,'--replay-ratio',.4,'--rows',100,'--epochs',2,
                  '--validation-ratio',.2,'--validation-rows',50,'--shuffle-buffer',16]
            log=run(*args,'--out',candidate)
            self.assertIn('target_rows 50/30/20',log)
            self.assertIn('validation_teacher 0',log);self.assertIn('validation_teacher 2',log)
            self.assertEqual(len(re.findall(r'^epoch .*replay_rows 20',log,re.M)),2)
            self.assertEqual(init.read_bytes(),raw)
            self.assertEqual(len(candidate.read_bytes()),len(raw))
            n=root/'deterministic.pfx';run(*args,'--out',n);self.assertEqual(n.read_bytes(),candidate.read_bytes())
            frozen=root/'frozen.pfx'
            run(*args,'--out',frozen,'--lr',0,'--policy-lr',0)
            self.assertEqual(frozen.read_bytes(),raw)
            legacy=root/'legacy.pfx'
            self.assertIn('Training DPL-X legacy',run(*args,'--out',legacy,'--optimizer','legacy'))
            self.assertNotEqual(legacy.read_bytes(),candidate.read_bytes())
            run(*args,'--replay',data,'--out',root/'overlap.pfx',code=1)
            rean=root/'reanalyzed'
            rargs=['reanalyze','--model',candidate,'--input',data,'--out',rean,
                   '--nodes',128,'--root-width',8,'--depth',3,'--workers',2,'--stride',2]
            self.assertIn('Completed reanalysis:',run(*rargs))
            retained=0;before={}
            for p in rean.glob('*.pf2'):
                source={fields(x)[0] for x in (data/p.name).read_text().splitlines()}
                for line in p.read_text().splitlines():
                    prefix,pairs=fields(line);self.assertIn(prefix,source);retained+=1
                before[p.name]=p.read_bytes()
            self.assertGreater(retained,0)
            self.assertIn('0 newly searched',run(*rargs))
            self.assertEqual(before,{p.name:p.read_bytes() for p in rean.glob('*.pf2')})
            run(*rargs,'--nodes',256,code=1)
            dest=root/'adaptive'
            largs=['loop','--init',init,'--teacher',teacher,'--out',dest,
                   '--generations',2,'--games',4,'--arena-games',8,'--nodes',64,'--arena-nodes',64,
                   '--workers',2,'--root-width',8,'--depth',2,'--rows',100,'--epochs',1,
                   '--start-teacher',.8,'--end-teacher',.2,'--threshold',1,'--lr',.0004,
                   '--replay-ratio',.5,'--validation-ratio',0]
            run(*largs,'--stop-after',1)
            promoted='promote true' in (dest/'gen001'/'arena'/'summary.txt').read_text()
            s=run(*largs)
            self.assertIn('Gen 1 already complete',s)
            if promoted:
                self.assertIn('reject_streak 0',s);self.assertIn('target_rows 20/40/40',s)
            else:
                self.assertIn('reject_streak 1',s);self.assertIn('target_rows 80/10/10',s)
                lr=float(re.search(r'value_lr ([^ ]+)',s).group(1));self.assertAlmostEqual(lr,.0002,places=8)
            self.assertTrue((dest/'champion.pfx').exists())

if __name__=='__main__':unittest.main()
