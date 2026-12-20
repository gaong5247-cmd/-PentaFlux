"""Pipe-driven GTP / Gomocup / YixinBoard regression suite."""
import re
import subprocess
import sys
import unittest
EXE = sys.argv.pop(1)

def run(mode, script):
    p = subprocess.run([EXE, '--protocol', mode], input=script, text=True,
                       capture_output=True, timeout=15, check=True)
    if p.stderr: raise AssertionError(p.stderr)
    return p.stdout

class ProtocolTests(unittest.TestCase):
    def test_gtp(self):
        s=run('gtp','''# comment
1 protocol_version
2 name
3 known_command genmove
4 known_command imaginary
5 boardsize 15
6 komi 6.5
7 play b A1
8 play w I1
9 play w H8
10 reg_genmove b
11 reg_genmove b
12 genmove b
13 undo
14 clear_board
15 boardsize 19
16 play b T19
17 play b A1
18 showboard
19 quit
''')
        res=s.strip().split('\n\n')
        self.assertEqual(len(res),19,s)
        self.assertEqual(res[:7],['=1 2','=2 PentaFlux','=3 true','=4 false','=5','=6','=7'])
        self.assertTrue(res[7].startswith('?8 '))
        self.assertEqual(res[8],'=9')
        self.assertRegex(res[9],r'^=10 [A-HJ-T][0-9]+$')
        self.assertEqual(res[9].split()[1],res[10].split()[1])
        self.assertEqual(res[9].split()[1],res[11].split()[1])
        self.assertTrue(res[16].startswith('?17 '))
        self.assertTrue(res[17].startswith('=18\n19 '))
        self.assertEqual(res[18],'=19')
    def test_piskvork_begin_takeback(self):
        s=run('piskvork','START 15\nINFO MAX_NODE 500\nABOUT\nBEGIN\nTAKEBACK 7,7\nBEGIN\n')
        lines=s.splitlines();self.assertEqual(lines[0],'OK');self.assertIn('PentaFlux',lines[1]);self.assertEqual(lines[2:],['7,7','OK','7,7'])
    def test_piskvork_board(self):
        s=run('piskvork','START 15\nINFO MAX_NODE 300\nBOARD\n7,7,2\nDONE\n')
        self.assertRegex(s,r'^OK\n\d+,\d+\n$');self.assertNotIn('\n7,7\n',s)
    def test_board_recovers_after_bad_input(self):
        s=run('piskvork','START 15\nBOARD\n7,7,2\n7,7,1\nDONE\nBEGIN\n')
        self.assertIn('ERROR duplicate BOARD coordinate',s);self.assertTrue(s.endswith('7,7\n'))
    def test_yixin(self):
        s=run('yixin','START 15\nYXSHOWINFO\nINFO SHOW_DETAIL 3\nINFO MAX_NODE 1000\nINFO MAX_DEPTH 2\nYXBOARD\n7,7,1\n7,8,2\nDONE\nYXBLOCK\n6,7\nDONE\nYXNBEST 3\nYXSHOWFORBID\n')
        self.assertIn('MESSAGE INFO MAX_THREAD_NUM 1',s);self.assertIn('INFO PV 0',s);self.assertIn('INFO BESTLINE ',s);self.assertIn('INFO PV DONE',s);self.assertIn('MESSAGE REALTIME BEST ',s);self.assertIn('FORBID .',s);self.assertNotIn('\n6,7\n',s)
        self.assertRegex(s,r'\n\d+,\d+\nFORBID \.\n$')
    def test_yixin_stop_and_rule_rejection(self):
        s=run('yixin','START 19\nINFO MAX_NODE 0\nINFO MAX_DEPTH 30\nYXBOARD\n9,9,1\n9,10,2\nDONE\nYXNBEST 1\nYXSTOP\nINFO RULE 4\nBEGIN\n')
        self.assertRegex(s,r'OK\n\d+,\d+\n');self.assertIn('only freestyle rule 0 supported',s)
    def test_gtp_win_and_undo(self):
        s=run('gtp','boardsize 15\nplay b A1\nplay w A2\nplay b B1\nplay w B2\nplay b C1\nplay w C2\nplay b D1\nplay w D2\nplay b E1\nfinal_score\nplay w E2\nundo\nfinal_score\nquit\n')
        self.assertIn('= B+1\n\n',s);self.assertIn('? game is over',s);self.assertIn('? game is not finished',s)
if __name__=='__main__':unittest.main()
