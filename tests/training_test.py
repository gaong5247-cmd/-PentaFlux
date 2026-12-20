"""Trainer integration: split/replay quotas, read-only validation, reanalysis, resume."""
import subprocess, sys, tempfile, unittest, re, struct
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
    def test_packed_teacher_equivalence_and_truncation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);txt=root/'teacher.pf1';binary=root/'teacher.pfb'
            a='PF1 15 2 112 113 2 114 100 111 -50\n'
            b='PF1 19 3 180 181 182 1 183 -200\n'
            txt.write_text((a+b)*12)
            one=struct.pack('<BHBHHHhHh',15,2,2,112,113,114,100,111,-50)
            two=struct.pack('<BHBHHHHh',19,3,1,180,181,182,183,-200)
            data=b'PFB1'+(one+two)*12
            binary.write_bytes(data)
            init=root/'init.pfx';pfx=root/'packed.pfx'
            run('train',txt,init,2,.001);run('train',binary,pfx,2,.001)
            self.assertEqual(init.read_bytes(),pfx.read_bytes())
            args=['train-mixed','--init',init,'--teacher-ratio',1,'--rows',60,
                  '--epochs',2,'--validation-ratio',0,'--shuffle-buffer',8]
            a=root/'mixed-text.pfx';b=root/'mixed-packed.pfx'
            run(*args,'--teacher',txt,'--out',a)
            run(*args,'--teacher',binary,'--out',b)
            self.assertEqual(a.read_bytes(),b.read_bytes())
            # Exercise teacher-directory discovery and mixed text/packed shards.
            ds=root/'both';ds.mkdir()
            (ds/'a.pfb').write_bytes(data);(ds/'b.pf1').write_text(txt.read_text())
            run(*args,'--teacher',ds,'--out',root/'both.pfx')
            dest=root/'packed-loop'
            loop_args=['loop','--init',init,'--teacher',binary,'--out',dest,
                       '--generations',1,'--games',4,'--arena-games',4,'--nodes',64,
                       '--arena-nodes',128,'--workers',2,'--depth',2,'--root-width',8,
                       '--rows',40,'--epochs',1,'--start-teacher',.8,'--end-teacher',.8,
                       '--validation-ratio',0,'--threshold',1]
            run(*loop_args)
            before=(dest/'gen001'/'candidate.pfx').read_bytes()
            self.assertIn('Gen 1 already complete',run(*loop_args))
            self.assertEqual(before,(dest/'gen001'/'candidate.pfx').read_bytes())
            for idx,bad in enumerate([b'nope',data[:-1],b'PFB1'+struct.pack('<BHBHh',15,0,1,999,0)]):
                binary.write_bytes(bad)
                run('train',binary,root/f'bad{idx}.pfx',1,.001,code=1)
    def test_growth_and_exact_reanalysis_budget(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);teacher=root/'teacher.pf1';init=root/'first.pfx'
            teacher.write_text('PF1 15 4 112 113 97 127 2 82 800 114 -600\n')
            run('train',teacher,init,1,.001)
            dest=root/'growth'
            args=['loop','--init',init,'--teacher',teacher,'--out',dest,
                  '--generations',3,'--selfplay-positions',40,'--selfplay-positions-step',20,
                  '--max-selfplay-positions',65,'--rows',100,'--rows-step',20,'--max-rows',125,
                  '--arena-games',4,'--nodes',64,'--arena-nodes',128,'--workers',3,
                  '--root-width',8,'--depth',2,'--epochs',1,'--start-teacher',.8,'--end-teacher',.8,
                  '--threshold',1,'--reanalyze-nodes',256,'--reanalyze-ratio',.5,
                  '--reanalyze-min-depth',1,'--validation-ratio',0]
            log1=run(*args,'--stop-after',1)
            self.assertIn('Data budget | train rows 100 | selfplay positions 40',log1)
            old=(dest/'gen001'/'candidate.pfx').read_bytes()
            log=run(*args,'--workers',1)
            self.assertIn('Gen 1 already complete',log)
            self.assertEqual((dest/'gen001'/'candidate.pfx').read_bytes(),old)
            for gen,rows,pos in [(1,100,40),(2,120,60),(3,125,65)]:
                output=log1 if gen==1 else log
                self.assertIn(f'Data budget | train rows {rows} | selfplay positions {pos}',output)
                self.assertIn(f'epoch 1 rows {rows}',output)
                path=dest/f'gen{gen:03}';raw=path/'selfplay';refined=path/'reanalyzed'
                actual=sum(len(p.read_text().splitlines()) for p in raw.glob('*.pf2'))
                target=(actual+1)//2
                retained=sum(len(p.read_text().splitlines()) for p in refined.glob('*.pf2'))
                self.assertGreaterEqual(actual,pos);self.assertGreater(retained,0)
                self.assertLessEqual(retained,target)
                self.assertIn(f'searched budget {target}/{target}',output)
            run(*args,'--rows-step',21,code=1)
            run(*args,'--games',2,code=1)
            run(*args,'--reanalyze-stride',2,code=1)
            raw=dest/'gen001'/'selfplay';source=dest/'gen001'/'reanalyzed'
            # Re-run exactly half the positions with different worker counts,
            # including a missing finished shard. Sample identities and labels
            # must be byte-identical, not just the total row count.
            a,b=root/'ratio-a',root/'ratio-b'
            common=['reanalyze','--model',init,'--input',raw,'--nodes',256,
                    '--root-width',8,'--ratio',.5,'--min-depth',1,'--seed',42]
            actual=sum(len(p.read_text().splitlines()) for p in raw.glob('*.pf2'))
            target=(actual+1)//2
            self.assertIn(f'{target} newly searched',run(*common,'--out',a,'--workers',3))
            before={p.name:p.read_bytes() for p in a.glob('*.pf2')}
            run(*common,'--out',b,'--workers',1)
            self.assertEqual(before,{p.name:p.read_bytes() for p in b.glob('*.pf2')})
            self.assertIn('0 newly searched',run(*common,'--out',a,'--workers',2))
            next(a.glob('*.pf2')).unlink()
            run(*common,'--out',a,'--workers',2)
            self.assertEqual(before,{p.name:p.read_bytes() for p in a.glob('*.pf2')})
            for p in a.glob('*.pf2'):
                inputs={fields(x)[0] for x in (raw/p.name).read_text().splitlines()}
                self.assertTrue(all(fields(x)[0] in inputs for x in p.read_text().splitlines()))
            run(*common,'--out',a,'--ratio',.4,code=1)

    def test_x2_upgrade_training_and_loop(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);teacher=root/'teacher.pf1';init=root/'first.pfx'
            teacher.write_text(('PF1 15 4 112 113 97 127 2 82 800 114 -600\n'
                                'PF1 15 3 112 113 97 2 127 150 98 -500\n')*16)
            run('train',teacher,init,1,.001)
            raw=init.read_bytes();up=root/'up.pfx'
            run('upgrade-model',init,up);u=up.read_bytes()
            bank=(256+4096+256*257//2+1296+2**18)*4
            self.assertEqual(u[:4],b'PFX2')
            self.assertEqual(u[4:len(raw)],raw[4:])
            self.assertEqual(u[len(raw):],bytes(bank*2))
            run('upgrade-model',init,up,code=1)
            args=['train-mixed','--init',init,'--architecture','x2','--freeze-base',1,
                  '--teacher',teacher,'--teacher-ratio',1,'--rows',128,'--epochs',1]
            for name,lr,plr in [('value',.001,0),('policy',0,.001),('both',.001,.001),('none',0,0)]:
                path=root/(name+'.pfx');run(*args,'--out',path,'--lr',lr,'--policy-lr',plr)
                trained=path.read_bytes();self.assertEqual(trained[:len(raw)],u[:len(raw)])
                self.assertEqual(trained[len(raw):len(raw)+bank]==bytes(bank),not lr)
                self.assertEqual(trained[len(raw)+bank:]==bytes(bank),not plr)
            self.assertEqual(init.read_bytes(),raw)
            run(*args,'--out',root/'legacy.pfx','--optimizer','legacy',code=1)
            run('search-bench','--model',root/'both.pfx','--positions',2,'--nodes',128,'--root-width',8)
            bad=root/'truncated.pfx';bad.write_bytes(u[:-4])
            run('search-bench','--model',bad,'--positions',1,code=1)
            dest=root/'x2-loop'
            largs=['loop','--init',init,'--teacher',teacher,'--out',dest,
                   '--generations',2,'--games',4,'--arena-games',8,'--nodes',64,'--arena-nodes',128,
                   '--workers',2,'--root-width',8,'--depth',2,'--rows',100,'--epochs',1,
                   '--start-teacher',.8,'--end-teacher',.8,'--threshold',1,
                   '--architecture','x2','--freeze-base',1,'--reanalyze-nodes',256,
                   '--reanalyze-stride',2,'--reanalyze-min-depth',2,'--validation-ratio',0]
            log=run(*largs,'--stop-after',1)
            self.assertIn('Completed reanalysis:',log)
            self.assertIn('Training DPL-X2 stable',log)
            first=dest/'gen001'/'candidate.pfx';candidate=first.read_bytes()
            self.assertEqual(candidate[:4],b'PFX2');self.assertEqual(candidate[4:len(raw)],raw[4:])
            self.assertNotEqual(candidate[len(raw):],bytes(bank*2))
            self.assertTrue(list((dest/'gen001'/'reanalyzed').glob('*.pf2')))
            log=run(*largs);self.assertIn('Gen 1 already complete',log)
            self.assertEqual(first.read_bytes(),candidate)
            self.assertTrue((dest/'champion.pfx').exists())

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
