#include <algorithm>
#include <atomic>
#include <cctype>
#include <thread>
#include <iomanip>
#include <array>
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
    int n=15, ply=0; std::array<int,MAX> a{};
    int side() const {return ply%2?2:1;}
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
struct Model{
    std::vector<float> value=std::vector<float>(TABLE), policy=std::vector<float>(TABLE), interaction=std::vector<float>(PAIR);
    float stone(const Board& b,int m)const{return sum4(value,codes(b,m,b.a[m]));}
    float rank(const Board& b,int m,int side)const{auto f=codes(b,m,side);float z=sum4(policy,f);for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)z+=interaction[pairkey(f[i],f[j])];return z;}
    void save(const fs::path& p)const{std::ofstream o(p,std::ios::binary);o.write("PFX1",4);for(auto* w:{&value,&policy,&interaction})o.write(reinterpret_cast<const char*>(w->data()),std::streamsize(w->size()*sizeof(float)));if(!o)throw std::runtime_error("model write failed");}
    void load(const fs::path& p){std::ifstream i(p,std::ios::binary);char h[4]{};i.read(h,4);if(std::string(h,4)!="PFX1")throw std::runtime_error("bad model header");for(auto* w:{&value,&policy,&interaction}){i.read(reinterpret_cast<char*>(w->data()),std::streamsize(w->size()*sizeof(float)));for(float x:*w)if(!std::isfinite(x))throw std::runtime_error("bad weight");}if(!i||i.peek()!=EOF)throw std::runtime_error("bad model size");}
};
// Values are black minus white. For a change, only occupied centers on the
// four lines through the changed cell, at distance <= 4, can change feature code.
struct State{
    Board b;const Model& model;double val=0;
    State(Board q,const Model& m):b(q),model(m){for(int i=0;i<b.n*b.n;++i)val+=contrib(i);}
    double contrib(int i)const{int c=b.a[i];return c==0?0:(c==1?1:-1)*model.stone(b,i);}
    template<class F> void affected(int m,F f){f(m);int x=m%b.n,y=m/b.n;for(int d=0;d<4;++d)for(int k=-4;k<=4;++k)if(k){int xx=x+k*DX[d],yy=y+k*DY[d];if(xx>=0&&xx<b.n&&yy>=0&&yy<b.n&&b.a[yy*b.n+xx])f(yy*b.n+xx);}}
    void move(int m){affected(m,[&](int x){val-=contrib(x);});b.play(m);affected(m,[&](int x){val+=contrib(x);});}
    void undo(int m){affected(m,[&](int x){val-=contrib(x);});b.undo(m);affected(m,[&](int x){val+=contrib(x);});}
    int eval()const{return int(std::clamp(val/(std::sqrt(double(std::max(1,b.ply))))*(b.side()==1?1:-1)*600.,-10000.,10000.));}
};
int heuristic(const Board& b,int m,int c){int x=m%b.n,y=m/b.n,total=0;for(int d=0;d<4;++d){int len=1,open=0;for(int s:{-1,1}){int k=1;while(k<=4&&b.get(x+s*k*DX[d],y+s*k*DY[d])==c){++len;++k;}open+=b.get(x+s*k*DX[d],y+s*k*DY[d])==0;}if(len>=5)return WIN;static constexpr int v[5]={0,1,8,40,250};total+=v[len]*(1+open*open);}return total;}
struct RootLine { int move=0, score=0; std::vector<int> pv; uint64_t nodes=0; };
struct Search {
    using Clock=std::chrono::steady_clock;
    State s;uint64_t nodes=0,limit=0;bool stopped=false;int completedDepth=0;
    const std::atomic_bool* cancel=nullptr;Clock::time_point start=Clock::now(),deadline=Clock::time_point::max();
    std::array<std::array<int,32>,32> pv{};std::array<int,32> lengths{};
    explicit Search(Board b,const Model& m,uint64_t l,uint64_t millis=0,const std::atomic_bool* c=nullptr):s(b,m),limit(l),cancel(c){if(millis)deadline=start+std::chrono::milliseconds(millis);}
    bool stop(){return stopped=stopped||(cancel&&cancel->load(std::memory_order_relaxed))||nodes>=limit||(deadline!=Clock::time_point::max()&&(nodes&63u)==0&&Clock::now()>=deadline);}
    std::vector<int> order(const std::array<bool,MAX>* blocked=nullptr){
        auto v=s.b.candidates();if(blocked){v.erase(std::remove_if(v.begin(),v.end(),[&](int i){return (*blocked)[i];}),v.end());if(v.empty())for(int i=0;i<s.b.n*s.b.n;++i)if(s.b.legal(i)&&!(*blocked)[i])v.push_back(i);}
        int c=s.b.side(),o=3-c;for(int m:v)if(s.b.win(m,c))return {m};std::vector<int> forced;for(int m:v)if(s.b.win(m,o))forced.push_back(m);if(!forced.empty())return forced;
        std::vector<std::pair<double,int>> rank;rank.reserve(v.size());for(int m:v)rank.push_back({heuristic(s.b,m,c)+0.8*heuristic(s.b,m,o)+20*s.model.rank(s.b,m,c),m});std::sort(rank.begin(),rank.end(),std::greater<>());v.clear();for(auto p:rank)v.push_back(p.second);return v;
    }
    int negamax(int depth,int alpha,int beta,int level){
        lengths[level]=0;if(stop())return s.eval();++nodes;
        if(!depth||s.b.ply==s.b.n*s.b.n)return s.eval();
        auto moves=order();if(moves.empty())return 0;int best=-WIN;int k=0;
        for(int m:moves){if(k++>=12)break;int c=s.b.side();int x;
            if(s.b.win(m,c)){x=WIN-level;lengths[level+1]=0;}
            else{s.move(m);x=-negamax(depth-1,-beta,-alpha,level+1);s.undo(m);if(stopped)return 0;}
            if(x>best){best=x;pv[level][0]=m;lengths[level]=1+lengths[level+1];for(int j=0;j<lengths[level+1];++j)pv[level][j+1]=pv[level+1][j];}
            alpha=std::max(alpha,x);if(alpha>=beta||x>=WIN-level)break;
        }return best;
    }
    std::vector<RootLine> root(int maxdepth=6,const std::array<bool,MAX>* blocked=nullptr){
        auto moves=order(blocked);if(moves.empty())return {};std::vector<RootLine> result={{moves[0],s.eval(),{moves[0]},0}};
        maxdepth=std::clamp(maxdepth,1,30);
        for(int d=1;d<=maxdepth&&!stop();++d){std::vector<RootLine> r;for(int m:moves){auto before=nodes;int c=s.b.side();if(s.b.win(m,c)){r={{m,WIN,{m},0}};break;}s.move(m);int sc=-negamax(d-1,-WIN,WIN,1);s.undo(m);if(stopped)break;RootLine l{m,sc,{m},nodes-before};for(int j=0;j<lengths[1];++j)l.pv.push_back(pv[1][j]);r.push_back(std::move(l));}if(stopped)break;std::stable_sort(r.begin(),r.end(),[](const auto& a,const auto& b){return a.score>b.score;});if(!r.empty()){completedDepth=d;result=std::move(r);moves.clear();for(const auto& p:result)moves.push_back(p.move);if(result[0].score>=WIN-30)break;}}
        return result;
    }
};
struct Row{Board b;std::vector<std::pair<int,int>> pv;};
Row parse(const std::string& line){std::istringstream in(line);std::string tag;Row r;int ply=0,n=0;in>>tag>>r.b.n>>ply;if(!in||tag!="PF1"||(r.b.n!=15&&r.b.n!=19)||ply<0||ply>=r.b.n*r.b.n)throw std::runtime_error("bad PF1 header");for(int i=0,m=0;i<ply;++i){if(!(in>>m)||!r.b.legal(m)||r.b.win(m,r.b.side()))throw std::runtime_error("bad PF1 history");r.b.play(m);}if(!(in>>n)||n<1||n>r.b.n*r.b.n)throw std::runtime_error("bad PF1 candidate count");std::array<bool,MAX> seen{};for(int i=0,m=0,v=0;i<n;++i){if(!(in>>m>>v)||!r.b.legal(m)||seen[m]||v<-32768||v>32767)throw std::runtime_error("bad PF1 move or score");seen[m]=true;r.pv.push_back({m,v});}std::string extra;if(in>>extra)throw std::runtime_error("extra PF1 fields");return r;}
void train(Model& m,const fs::path& data,const fs::path& output,int epochs,float lr){std::vector<fs::path> paths;if(fs::is_directory(data)){for(auto& e:fs::directory_iterator(data))if(e.path().extension()==".pf1")paths.push_back(e.path());}else paths.push_back(data);std::sort(paths.begin(),paths.end());if(paths.empty())throw std::runtime_error("no data shards");for(int ep=0;ep<epochs;++ep){uint64_t count=0,pairs=0;double sq=0;auto start=std::chrono::steady_clock::now();for(auto& path:paths){std::ifstream f(path);if(!f)throw std::runtime_error("cannot read dataset");std::string line;while(std::getline(f,line)){auto r=parse(line);auto& b=r.b;int c=b.side();float scale=1/std::sqrt(float(std::max(b.ply,1)));float pred=0;for(int i=0;i<b.n*b.n;++i)if(b.a[i])pred+=(b.a[i]==c?1:-1)*m.stone(b,i)*scale;float target=std::tanh(r.pv.front().second/600.f);float y=std::tanh(pred),e=target-y;sq+=e*e;float g=lr*e*(1-y*y)*scale;for(int i=0;i<b.n*b.n;++i)if(b.a[i])for(auto key:codes(b,i,b.a[i]))m.value[key]+=g*(b.a[i]==c?1:-1);auto best=r.pv.front();for(size_t k=1;k<r.pv.size();++k){auto alt=r.pv[k];if(best.second<=alt.second)continue;float gap=std::clamp((best.second-alt.second)/600.f,0.05f,2.f);float delta=m.rank(b,best.first,c)-m.rank(b,alt.first,c);float p=lr*0.25f*(gap-std::clamp(delta,-4.f,4.f));auto update=[&](int move,float z){auto f=codes(b,move,c);for(auto key:f)m.policy[key]+=z;for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)m.interaction[pairkey(f[i],f[j])]+=z;};update(best.first,p);update(alt.first,-p);++pairs;}++count;}}if(!count)throw std::runtime_error("empty dataset");auto sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::cout<<"epoch "<<ep+1<<" rows "<<count<<" value_mse "<<sq/count<<" ranking_pairs "<<pairs<<" rows/s "<<count/std::max(sec,.001)<<'\n';m.save(output);}}
#include "protocol.hpp"
void test(){Model m;std::mt19937 rng(42);for(auto& x:m.value)x=float(int(rng()%1000)-500)/1000;Board b;State s(b,m);std::vector<int> moves;for(int i=0;i<40;++i){auto v=s.b.candidates();int p=v[rng()%v.size()];s.move(p);moves.push_back(p);State fresh(s.b,m);if(std::abs(fresh.val-s.val)>1e-5)throw std::runtime_error("incremental mismatch");}while(!moves.empty()){s.undo(moves.back());moves.pop_back();State fresh(s.b,m);if(std::abs(fresh.val-s.val)>1e-5)throw std::runtime_error("undo mismatch");}auto r=parse("PF1 15 2 112 113 2 114 100 111 50");if(r.pv.size()!=2)throw std::runtime_error("bad parser test");Board t;for(int i=0;i<4;++i){t.play(112+i);t.play(15+i);}Search ss(t,m,100);auto pv=ss.root();if(!t.win(pv.front().move,1))throw std::runtime_error("missed mate");std::cout<<"PASS\n";}
int main(int argc,char**argv){try{Model m;if(argc>1&&std::string(argv[1])=="test"){test();return 0;}if(argc>1&&std::string(argv[1])=="train"){if(argc<4||argc>7)throw std::runtime_error("train DATA MODEL [EPOCHS] [LR] [INIT_MODEL]");if(argc>6)m.load(argv[6]);int epochs=argc>4?std::stoi(argv[4]):3;float lr=argc>5?std::stof(argv[5]):.001f;if(epochs<1||lr<=0||!std::isfinite(lr))throw std::runtime_error("invalid training settings");train(m,argv[2],argv[3],epochs,lr);return 0;}std::string mode="piskvork";bool explicitModel=false;for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--help"||a=="-h"){std::cout<<"pentaflux [--protocol piskvork|yixin|gtp] [--model FILE]\n";return 0;}if(a=="--protocol"||a=="--mode"){if(++i>=argc)throw std::runtime_error("missing protocol");mode=argv[i];}else if(a=="gtp"||a=="piskvork"||a=="yixin"||a=="gomocup")mode=a;else if(a=="--model"){if(++i>=argc)throw std::runtime_error("missing model");m.load(argv[i]);explicitModel=true;}else if(!a.empty()&&a[0]=='-')throw std::runtime_error("unknown flag: "+a);else {m.load(a);explicitModel=true;}}if(!explicitModel){auto p=fs::absolute(argv[0]).parent_path()/"pentaflux.pfx";if(fs::is_regular_file(p))m.load(p);}if(mode=="gtp")return gtp(m);if(mode=="piskvork"||mode=="gomocup"||mode=="yixin")return piskvork(m,mode=="yixin");throw std::runtime_error("unknown protocol: "+mode);}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
