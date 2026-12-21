#include <algorithm>
#include <atomic>
#include <cctype>
#include <thread>
#include <mutex>
#include <exception>
#include <optional>
#include <memory>
#include <iomanip>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif
namespace fs=std::filesystem;
constexpr int MAX=19*19, TABLE=65536, PAIR=65536, WIN=1000000;
constexpr std::array<int,4> DX={1,0,1,1}, DY={0,1,1,-1};
using Codes=std::array<unsigned,4>;
struct Board {
    int n=15, ply=0; std::array<int,MAX> a{}; bool flipped=false;
    int side() const {return ((ply%2)!=flipped)?2:1;}
    bool legal(int m) const {return m>=0&&m<n*n&&!a[m];}
    int get(int x,int y) const {return x<0||y<0||x>=n||y>=n?3:a[y*n+x];}
    void play(int m){if(!legal(m))throw std::runtime_error("illegal move");a[m]=side();++ply;}
    void undo(int m){a[m]=0;--ply;}
    bool win(int m,int c) const {
        int x=m%n,y=m/n;
        for(int d=0;d<4;++d){int count=1;for(int s:{-1,1})for(int k=1;k<5;++k){if(get(x+s*k*DX[d],y+s*k*DY[d])!=c)break;++count;}if(count>=5)return true;}
        return false;
    }
    bool nearby(int m)const{if(!ply)return m==(n/2)*n+n/2;int x=m%n,y=m/n;for(int j=-2;j<=2;++j)for(int i=-2;i<=2;++i){int q=get(x+i,y+j);if(q==1||q==2)return true;}return false;}
    std::vector<int> candidates()const{std::vector<int> v;for(int i=0;i<n*n;++i)if(legal(i)&&nearby(i))v.push_back(i);return v;}
};
unsigned code(const Board& b,int m,int d,int c){
    unsigned f=0,r=0;int idx=0,x=m%b.n,y=m/b.n;
    for(int k=-4;k<=4;++k)if(k){int p=b.get(x+k*DX[d],y+k*DY[d]);unsigned v=p==0?0:p==3?3:p==c?1:2;f|=v<<(2*idx);r|=v<<(2*(7-idx));++idx;}
    return std::min(f,r);
}
Codes codes(const Board& b,int m,int c){Codes x{};for(int d=0;d<4;++d)x[d]=code(b,m,d,c);return x;}
unsigned pairkey(unsigned a,unsigned b){if(a>b)std::swap(a,b);unsigned x=(a*0x9e3779b1u)^(b*0x85ebca6bu);x^=x>>16;return x&(PAIR-1);}
float sum4(const std::vector<float>& w,const Codes& f){
#if defined(__AVX2__) || defined(_M_AVX2)
    __m128i ix=_mm_set_epi32(int(f[3]),int(f[2]),int(f[1]),int(f[0]));
    __m128 v=_mm_i32gather_ps(w.data(),ix,4);
    v=_mm_hadd_ps(v,v);v=_mm_hadd_ps(v,v);return _mm_cvtss_f32(v);
#else
    return w[f[0]]+w[f[1]]+w[f[2]]+w[f[3]];
#endif
}
#include "features.hpp"
struct Model{
    std::vector<float> value=std::vector<float>(TABLE), policy=std::vector<float>(TABLE), interaction=std::vector<float>(PAIR);
    std::vector<float> extraValue,extraPolicy;
    bool extended()const{return !extraValue.empty();}
    void upgrade(){if(!extended()){extraValue.resize(x2::COUNT);extraPolicy.resize(x2::COUNT);}}
    float stone(const Codes& f)const{float z=sum4(value,f);if(extended())z+=x2::sum(extraValue,x2::keys(f));return z;}
    float stone(const Board& b,int m)const{return stone(codes(b,m,b.a[m]));}
    float rank(const Board& b,int m,int side)const{auto f=codes(b,m,side);float z=sum4(policy,f);for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)z+=interaction[pairkey(f[i],f[j])];if(extended())z+=x2::sum(extraPolicy,x2::keys(f));return z;}
    void save(const fs::path& p)const{std::ofstream o(p,std::ios::binary);o.write(extended()?"PFX2":"PFX1",4);for(auto* w:{&value,&policy,&interaction,&extraValue,&extraPolicy})if(!w->empty())o.write(reinterpret_cast<const char*>(w->data()),std::streamsize(w->size()*sizeof(float)));if(!o)throw std::runtime_error("model write failed");}
    void load(const fs::path& p){std::ifstream i(p,std::ios::binary);char h[4]{};i.read(h,4);auto tag=std::string(h,4);if(tag=="PFX2")upgrade();else if(tag=="PFX1"){extraValue.clear();extraPolicy.clear();}else throw std::runtime_error("bad model header");for(auto* w:{&value,&policy,&interaction,&extraValue,&extraPolicy})if(!w->empty()){i.read(reinterpret_cast<char*>(w->data()),std::streamsize(w->size()*sizeof(float)));for(float x:*w)if(!std::isfinite(x))throw std::runtime_error("bad weight");}if(!i||i.peek()!=EOF)throw std::runtime_error("bad model size");}
};
// Values are black minus white. For a change, only occupied centers on the
// four lines through the changed cell, at distance <= 4, can change feature code.
struct State{
    Board b;const Model& model;double val=0;
    std::array<Codes,MAX> cached{};std::array<double,MAX> contributions{};
    State(Board q,const Model& m):b(q),model(m){for(int i=0;i<b.n*b.n;++i)if(b.a[i]){if(model.extended()){cached[i]=codes(b,i,b.a[i]);val+=contributions[i]=(b.a[i]==1?1:-1)*model.stone(cached[i]);}else val+=contrib(i);}}
    double contrib(int i)const{int c=b.a[i];return c==0?0:(c==1?1:-1)*model.stone(b,i);}
    template<class F> void affected(int m,F f){f(m);int x=m%b.n,y=m/b.n;for(int d=0;d<4;++d)for(int k=-4;k<=4;++k)if(k){int xx=x+k*DX[d],yy=y+k*DY[d];if(xx>=0&&xx<b.n&&yy>=0&&yy<b.n&&b.a[yy*b.n+xx])f(yy*b.n+xx);}}
    // Every other affected occupied center changes in exactly one direction.
    // Replace its cached contribution rather than recoding all four lines twice.
    void refresh(int m){
        val-=contributions[m];contributions[m]=0;
        if(b.a[m]){cached[m]=codes(b,m,b.a[m]);val+=contributions[m]=(b.a[m]==1?1:-1)*model.stone(cached[m]);}
        int x=m%b.n,y=m/b.n;
        for(int d=0;d<4;++d)for(int k=-4;k<=4;++k)if(k){int xx=x+k*DX[d],yy=y+k*DY[d];if(xx<0||xx>=b.n||yy<0||yy>=b.n)continue;int i=yy*b.n+xx,c=b.a[i];if(!c)continue;
            val-=contributions[i];cached[i][d]=code(b,i,d,c);val+=contributions[i]=(c==1?1:-1)*model.stone(cached[i]);}
    }
    void move(int m){if(model.extended()){b.play(m);refresh(m);return;}affected(m,[&](int x){val-=contrib(x);});b.play(m);affected(m,[&](int x){val+=contrib(x);});}
    void undo(int m){if(model.extended()){b.undo(m);refresh(m);return;}affected(m,[&](int x){val-=contrib(x);});b.undo(m);affected(m,[&](int x){val+=contrib(x);});}
    int eval()const{return int(std::clamp(val/(std::sqrt(double(std::max(1,b.ply))))*(b.side()==1?1:-1)*600.,-10000.,10000.));}
};
int heuristic(const Board& b,int m,int c){int x=m%b.n,y=m/b.n,total=0;for(int d=0;d<4;++d){int len=1,open=0;for(int s:{-1,1}){int k=1;while(k<=4&&b.get(x+s*k*DX[d],y+s*k*DY[d])==c){++len;++k;}open+=b.get(x+s*k*DX[d],y+s*k*DY[d])==0;}if(len>=5)return WIN;static constexpr int v[5]={0,1,8,40,250};total+=v[len]*(1+open*open);}return total;}
#include "threat.hpp"
#include "search.hpp"
#include "training.hpp"
#include "selfplay.hpp"
#include "arena.hpp"
#include "reanalyze.hpp"
#include "progression.hpp"
#include "loop.hpp"
#include "protocol.hpp"
#include "bench.hpp"
#include "threat_cli.hpp"
void threatRegression(){
    auto board=[](std::initializer_list<int> moves){Board b;for(int m:moves)b.play(m);return b;};
    auto check=[](Board b,const threat::Proof& p){if(!p.won||p.pv.empty()||p.pv.size()%2==0)throw std::runtime_error("invalid proof");int attacker=b.side();for(size_t i=0;i<p.pv.size();++i){int m=p.pv[i];if(!b.legal(m))throw std::runtime_error("illegal proof move");bool won=b.win(m,b.side());if(won!=(i+1==p.pv.size())||(won&&b.side()!=attacker))throw std::runtime_error("proof terminal mismatch");b.play(m);}};
    auto vcf=board({111,110,112,0,113,14,84,210,99,224});threat::Solver a(vcf,10000);auto p=a.attack(5,false);check(vcf,p);if(p.pv.size()!=5||a.b.a!=vcf.a||a.b.ply!=vcf.ply)throw std::runtime_error("VCF chain or restore");
    auto cross=board({111,0,113,14,97,210,127,224});threat::Solver b(cross,10000),c(cross,10000);if(b.attack(5,false).won)throw std::runtime_error("VCF falsely proved three");auto q=c.attack(5,true);check(cross,q);if(q.pv.size()!=5||c.b.a!=cross.a||c.b.ply!=cross.ply)throw std::runtime_error("VCT chain or restore");
    auto danger=board({111,1,112,2,113,3,224,4});threat::Solver d(danger,10000);if(d.attack(13,false).won||d.attack(13,true).won)throw std::runtime_error("ignored counterwin");
    threat::Solver tiny(cross,2);if(tiny.attack(5,true).won||!tiny.exhausted)throw std::runtime_error("budget false proof");
    std::array<bool,MAX> blocked;blocked.fill(true);blocked[50]=false;threat::Solver e(cross,10000);if(e.attack(5,true,&blocked).won)throw std::runtime_error("blocked root proof");
    Model model;Search search(vcf,model,512);auto lines=search.root(6,nullptr,24);if(lines.empty()||lines.front().score<WIN-30||!search.vcfWins||search.nodes>512)throw std::runtime_error("VCF integration");
    Search three(cross,model,2048);lines=three.root(6,nullptr,24);if(lines.empty()||lines.front().score<WIN-30||!three.vctWins||three.nodes>2048)throw std::runtime_error("VCT integration");
    std::cout<<"Threat regression: VCF "<<a.nodes<<" nodes, VCT "<<c.nodes<<" nodes, counterwin/budget/blocked verified\n";
}
void searchRegression(){
    Model m;Board b;for(int p:{0,3,6,9,120,123,126,129})b.play(p);
    Search z(b,m,200000);auto initial=z.key;auto mv=b.candidates().front();z.move(mv);if(z.key!=Search::hash(z.s.b))throw std::runtime_error("hash make");z.undo(mv);if(z.key!=initial)throw std::runtime_error("hash undo");z.pass();if(z.key!=Search::hash(z.s.b)||z.s.b.ply!=b.ply)throw std::runtime_error("null hash");z.pass();if(z.key!=initial||z.s.b.a!=b.a)throw std::runtime_error("null restore");
    Board gap;gap.play(112);gap.play(0);gap.play(114);gap.play(30);if(!Search::tactical(gap,116,1))throw std::runtime_error("gapped threat not detected");
    int n=z.negamax(5,-1001,-1000,1);if(n< -1000||!z.nullAttempts||!z.nullCuts||z.key!=initial||z.s.b.flipped)throw std::runtime_error("guarded null verification test");
    Search r(b,m,200000);r.negamax(4,100,101,1,false);if(!r.lmrReductions||r.key!=initial)throw std::runtime_error("LMR regression");
    SearchOptions base{false,false,false,false,false,false}, exact{true,true,false,false,true,false};
    Board t;for(int p:{112,113,97,127,98,126})t.play(p);Search a(t,m,1000000,0,nullptr,base),c(t,m,1000000,0,nullptr,exact);
    auto x=a.root(3,nullptr,8),y=c.root(3,nullptr,8);if(a.completedDepth!=3||c.completedDepth!=3||x.size()!=y.size())throw std::runtime_error("PVS depth regression");
    for(auto& line:x){auto it=std::find_if(y.begin(),y.end(),[&](const auto& q){return q.move==line.move;});if(it==y.end()||it->score!=line.score)throw std::runtime_error("PVS/TT score mismatch");}
    Search bestOnly(t,m,1000000,0,nullptr,exact);
    auto best=bestOnly.root(3,nullptr,8,true);
    if(bestOnly.completedDepth!=3||best.size()!=1||best.front().score!=y.front().score||
       best.front().move!=y.front().move||bestOnly.nodes>a.nodes)
        throw std::runtime_error("single-PV root search regression");
    if(Search::fromTT(Search::toTT(WIN-8,4),2)!=WIN-6||Search::fromTT(Search::toTT(-WIN+8,4),2)!=-WIN+6)throw std::runtime_error("TT mate distance");
    std::cout<<"Search regression: TT hits "<<c.ttHits<<" | LMR "<<r.lmrReductions<<" | null attempts/cuts "<<z.nullAttempts<<"/"<<z.nullCuts<<" | baseline/optimized nodes "<<a.nodes<<"/"<<c.nodes<<"\n";
}
void tacticalLeafRegression(){
    Model model;SearchOptions opts{false,false,false,false,false,false};
    // Black creates two distinct winning endpoints. Depth-one search used
    // to return the static zero-model score for this forced win.
    Board b;for(int m:{111,0,112,14,113,210})b.play(m);
    Search search(b,model,1000,0,nullptr,opts);
    auto lines=search.root(1,nullptr,24);
    if(lines.empty()||lines.front().score!=WIN-2||lines.front().pv.size()!=3)
        throw std::runtime_error("depth-one open-four horizon regression");
    Board forced;for(int m:{111,110,112,0,113,14,114})forced.play(m);
    Search defense(forced,model,1000,0,nullptr,opts);
    auto before=defense.key;
    if(defense.negamax(0,-WIN,WIN,1)!=0||defense.lengths[1]!=1||defense.pv[1][0]!=115||
       defense.key!=before||defense.s.b.a!=forced.a)
        throw std::runtime_error("forced leaf defense regression");
    // One shared winning square across multiple directions is not a double win.
    Board cross;for(int m:{110,0,111,1,113,2,114,4,82,5,97,6,127,8,142,9})cross.play(m);
    ImmediateThreats shared(cross);
    auto same=shared.firstTwo(1);
    if(same[0]!=112||same[1]>=0)throw std::runtime_error("crossing threat deduplication");
    // Compare cached threats against exhaustive legal placements on both
    // board sizes, including make/undo and gapped/edge positions.
    std::mt19937 rng(17);
    for(int n:{15,19})for(int game=0;game<8;++game){
        Board q;q.n=n;Search t(q,model,1000,0,nullptr,opts);std::vector<int> moves;
        auto verify=[&](){
            for(int c:{1,2}){
                std::vector<int> all;
                for(int m=0;m<n*n;++m)if(t.s.b.legal(m)&&t.s.b.win(m,c))all.push_back(m);
                auto a=t.immediate.firstTwo(c);
                if((a[0]>=0)!=(!all.empty())||(a[1]>=0)!=(all.size()>=2)||
                   (a[0]>=0&&std::find(all.begin(),all.end(),a[0])==all.end())||
                   (a[1]>=0&&(a[0]==a[1]||std::find(all.begin(),all.end(),a[1])==all.end())))
                    throw std::runtime_error("incremental immediate threat mismatch");
            }
        };
        for(int ply=0;ply<80;++ply){auto v=t.s.b.candidates();int m=v[rng()%v.size()];t.move(m);moves.push_back(m);verify();}
        while(!moves.empty()){t.undo(moves.back());moves.pop_back();verify();}
    }
    std::cout<<"Tactical leaf regression: forced defense, open-four mate, distinct crossing squares, 15/19 make/undo PASS\n";
}
void trainingRegression(){
    TrainOptions o;TrainStats stats;Model m;m.value[0]=10.f;auto r=parse("PF1 15 1 112 2 113 10000 114 0");learn(m,r,o,stats);
    if(m.value[0]>=10.f||!std::isfinite(stats.valueCE))throw std::runtime_error("saturated value could not recover");
    auto won=parse("PF2 15 1 1 2 112 113 114 2 114 0 0 0");auto lost=won;lost.outcome=-1;
    Model a,b;TrainStats as,bs;learn(a,won,o,as);learn(b,lost,o,bs);
    if(!as.policyOutcomeRows||!bs.policyOutcomeRows||!as.policyGradientRows||a.rank(won.b,114,1)<=a.rank(won.b,0,1)||b.rank(lost.b,114,1)>=b.rank(lost.b,0,1))throw std::runtime_error("policy outcome credit regression");
    auto bad=won;bad.pv[0].second=2000;bad.played=0;TrainStats skipped;Model c;learn(c,bad,o,skipped);
    if(skipped.policyOutcomeRows)throw std::runtime_error("large-regret policy credit");
    auto tied=won;tied.outcome=UNKNOWN_OUTCOME;auto unchanged=a.policy;auto interactions=a.interaction;TrainStats tiedStats;learn(a,tied,o,tiedStats);
    if(a.policy!=unchanged||a.interaction!=interactions||tiedStats.policyGradientRows)throw std::runtime_error("ambiguous ties erased prior policy");
    auto before=a.value;auto prior=a.policy;TrainStats valid;learn(a,won,o,valid,false);
    if(a.value!=before||a.policy!=prior)throw std::runtime_error("validation mutated weights");
    // D4 symmetry is already intrinsic to directional reverse-canonicalized
    // feature codes and unordered direction pair interactions.
    auto rotate=[](int m){return (m%15)*15+14-m/15;};
    Board rotated;for(int p:{112,113})rotated.play(rotate(p));
    if(std::abs(a.rank(won.b,114,1)-a.rank(rotated,rotate(114),1))>1e-6||std::abs(State(won.b,a).val-State(rotated,a).val)>1e-6)throw std::runtime_error("D4 invariance");
    std::cout<<"Training regression: saturated BCE, tie outcome credit, regret guard, read-only validation, symmetry PASS\n";
}
void x2Regression(){
    // Exhaustive short pair address uniqueness and reversed pattern invariance.
    std::vector<bool> seen(x2::SHORT_PAIR);
    for(unsigned b=0;b<x2::SHORT;++b)for(unsigned a=0;a<=b;++a){auto k=x2::exactPair(a,b);if(k>=seen.size()||seen[k]||k!=x2::exactPair(b,a))throw std::runtime_error("short pair collision");seen[k]=true;}
    const auto& lut=x2::lut();
    for(unsigned f=0;f<TABLE;++f){auto a=lut[f],b=lut[x2::reverse(f,8)];if(a.shortCode!=b.shortCode||a.medium!=b.medium||a.threat!=b.threat)throw std::runtime_error("X2 reversal mismatch");}
    auto shape=[](std::initializer_list<int> own,std::initializer_list<int> blocked={}){Board b;int m=112;for(int k:own)b.a[m+k]=1;for(int k:blocked)b.a[m+k]=2;return x2::lut()[code(b,m,0,1)].threat;};
    if(shape({-1,1})!=x2::Three||shape({-1,1,2})!=x2::DoubleWin||shape({-1,1,2},{-2})!=x2::Four||
       shape({-2,1,2})!=x2::Four||shape({-2,-1,1,2})!=x2::Five||shape({-1,1},{-2,2})!=x2::Quiet)throw std::runtime_error("X2 local tactics mismatch");
    if(x2::combo({x2::Three,x2::Three,x2::Quiet,x2::Quiet})==x2::combo({x2::Three,x2::Four,x2::Quiet,x2::Quiet})||
       x2::combo({x2::Four,x2::Four,x2::Quiet,x2::Quiet})==x2::combo({x2::Three,x2::Four,x2::Quiet,x2::Quiet}))throw std::runtime_error("X2 threat combinations aliased");
    std::mt19937 rng(9);Model base;for(auto* w:{&base.value,&base.policy,&base.interaction})for(auto& x:*w)x=float(int(rng()%101)-50)/1000;
    Model m=base;m.upgrade();Board b;for(int p:{112,113,97,127,98,126})b.play(p);
    if(m.rank(b,114,1)!=base.rank(b,114,1)||State(b,m).val!=State(b,base).val)throw std::runtime_error("zero residual changed baseline");
    for(auto* w:{&m.extraValue,&m.extraPolicy})for(auto& x:*w)x=float(int(rng()%101)-50)/1000;
    for(int n:{15,19}){Board q;q.n=n;State st(q,m);std::vector<int> history;
        for(int i=0;i<70;++i){auto moves=st.b.candidates();int p=moves[rng()%moves.size()];st.move(p);history.push_back(p);if(std::abs(State(st.b,m).val-st.val)>1e-5)throw std::runtime_error("X2 incremental make");}
        while(!history.empty()){st.undo(history.back());history.pop_back();if(std::abs(State(st.b,m).val-st.val)>1e-5)throw std::runtime_error("X2 incremental undo");}}
    // D4 invariance of both non-zero heads.
    Board r;for(int p:{112,113,97,127,98,126})r.play((p%15)*15+14-p/15);
    if(std::abs(m.rank(b,114,1)-m.rank(r,(114%15)*15+14-114/15,1))>1e-6||std::abs(State(b,m).val-State(r,m).val)>1e-5)throw std::runtime_error("X2 D4 invariance");
    TrainOptions o;o.freezeBase=true;TrainStats stats;auto row=parse("PF1 15 4 112 113 97 127 2 82 800 114 -600");
    auto value=m.extraValue,policy=m.extraPolicy;learn(m,row,o,stats);
    if(m.value!=base.value||m.policy!=base.policy||m.interaction!=base.interaction||m.extraValue==value||m.extraPolicy==policy)throw std::runtime_error("X2 frozen base or residual gradient mismatch");
    std::cout<<"DPL-X2 regression: exact pairs, reversal, tactics, D4, incremental 15/19, frozen base PASS\n";
}
void test(){progression::regression();x2Regression();threatRegression();searchRegression();tacticalLeafRegression();trainingRegression();Model m;std::mt19937 rng(42);for(auto& x:m.value)x=float(int(rng()%1000)-500)/1000;Board b;State s(b,m);std::vector<int> moves;for(int i=0;i<40;++i){auto v=s.b.candidates();int p=v[rng()%v.size()];s.move(p);moves.push_back(p);State fresh(s.b,m);if(std::abs(fresh.val-s.val)>1e-5)throw std::runtime_error("incremental mismatch");}while(!moves.empty()){s.undo(moves.back());moves.pop_back();State fresh(s.b,m);if(std::abs(fresh.val-s.val)>1e-5)throw std::runtime_error("undo mismatch");}auto r=parse("PF1 15 2 112 113 2 114 100 111 50");if(r.pv.size()!=2)throw std::runtime_error("bad parser test");Board t;for(int i=0;i<4;++i){t.play(112+i);t.play(15+i);}Search ss(t,m,100);auto pv=ss.root();if(!t.win(pv.front().move,1))throw std::runtime_error("missed mate");std::cout<<"PASS\n";}
int main(int argc,char**argv){try{Model m;if(argc>1&&std::string(argv[1])=="upgrade-model"){if(argc!=4)throw std::runtime_error("upgrade-model INPUT OUTPUT");if(fs::exists(argv[3]))throw std::runtime_error("refusing to overwrite model");m.load(argv[2]);m.upgrade();m.save(argv[3]);std::cout<<"DPL-X2 "<<3*TABLE+2*x2::COUNT<<" weights; existing weights preserved\n";return 0;}if(argc>1&&std::string(argv[1])=="reanalyze")return reanalysis::cli(argc,argv);if(argc>1&&std::string(argv[1])=="threat")return threat_cli(argc,argv);if(argc>1&&std::string(argv[1])=="search-bench")return search_bench(argc,argv);if(argc>1&&std::string(argv[1])=="arena")return league::arena_cli(argc,argv);if(argc>1&&std::string(argv[1])=="promote")return league::promote_cli(argc,argv);if(argc>1&&std::string(argv[1])=="loop")return curriculum::cli(argc,argv);if(argc>1&&std::string(argv[1])=="test"){test();return 0;}if(argc>1&&std::string(argv[1])=="selfplay")return selfplay_cli(argc,argv);if(argc>1&&std::string(argv[1])=="train-mixed")return mixed_cli(argc,argv);if(argc>1&&std::string(argv[1])=="train"){if(argc<4||argc>7)throw std::runtime_error("train DATA MODEL [EPOCHS] [LR] [INIT_MODEL]");if(argc>6)m.load(argv[6]);int epochs=argc>4?std::stoi(argv[4]):3;float lr=argc>5?std::stof(argv[5]):.001f;if(epochs<1||lr<=0||!std::isfinite(lr))throw std::runtime_error("invalid training settings");train(m,argv[2],argv[3],epochs,lr);return 0;}std::string mode="piskvork";bool explicitModel=false;for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--help"||a=="-h"){std::cout<<"pentaflux [--protocol piskvork|yixin|gtp] [--model FILE]\npentaflux upgrade-model INPUT OUTPUT\npentaflux selfplay --model FILE --out DIR [--games N --workers N --nodes N]\npentaflux reanalyze --model FILE --input DIR --out DIR\npentaflux threat --moves LIST [--mode vcf|vct]\npentaflux search-bench [--model FILE --nodes N --positions N]\npentaflux arena --champion FILE --candidate FILE --out DIR\npentaflux promote --champion FILE --candidate FILE --arena DIR --out FILE\npentaflux loop --init FILE --teacher DIR --out DIR\npentaflux train-mixed --teacher DIR --selfplay DIR --init FILE --out FILE [--teacher-ratio F --rows N]\n";return 0;}if(a=="--protocol"||a=="--mode"){if(++i>=argc)throw std::runtime_error("missing protocol");mode=argv[i];}else if(a=="gtp"||a=="piskvork"||a=="yixin"||a=="gomocup")mode=a;else if(a=="--model"){if(++i>=argc)throw std::runtime_error("missing model");m.load(argv[i]);explicitModel=true;}else if(!a.empty()&&a[0]=='-')throw std::runtime_error("unknown flag: "+a);else {m.load(a);explicitModel=true;}}if(!explicitModel){auto p=fs::absolute(argv[0]).parent_path()/"pentaflux.pfx";if(fs::is_regular_file(p))m.load(p);}if(mode=="gtp")return gtp(m);if(mode=="piskvork"||mode=="gomocup"||mode=="yixin")return piskvork(m,mode=="yixin");throw std::runtime_error("unknown protocol: "+mode);}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
