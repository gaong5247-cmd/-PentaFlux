#pragma once
// Native selective Gomoku search. Root MultiPV scores retain full windows;
// pruning and reductions are restricted to interior nodes.
struct RootLine { int move=0, score=0; std::vector<int> pv; uint64_t nodes=0; };
struct SearchOptions {bool tt=true,pvs=true,lmr=true,nullMove=true,ordering=true,threats=true;};
// Incremental four-direction bit-lines. Each placement changes only four
// lines. A winning hole is an empty cell in a five-cell window whose other
// four cells are friendly. This also handles gaps, edges and overlines.
struct ImmediateThreats {
    static constexpr int STRIDE=37, LINES=4*STRIDE;
    struct Line { uint32_t valid=0; std::array<uint32_t,2> stones{},wins{}; };
    int n;
    std::array<Line,LINES> lines{};
    std::array<std::array<uint64_t,3>,2> active{};
    explicit ImmediateThreats(const Board& b):n(b.n){
        for(int m=0;m<n*n;++m) for(int d=0;d<4;++d){
            auto [i,bit]=address(m,d);
            lines[i].valid|=bit;
            if(b.a[m])lines[i].stones[b.a[m]-1]|=bit;
        }
        for(int i=0;i<LINES;++i)refresh(i);
    }
    std::pair<int,uint32_t> address(int m,int d)const{
        int x=m%n,y=m/n;
        int line=d==0?y:d==1?x:d==2?x-y+n-1:x+y;
        return {d*STRIDE+line,1u<<(d==1?y:x)};
    }
    int square(int i,int offset)const{
        int d=i/STRIDE,line=i%STRIDE;
        if(d==0)return line*n+offset;
        if(d==1)return offset*n+line;
        int y=d==2?offset-line+n-1:line-offset;
        return y*n+offset;
    }
    static uint32_t holes(uint32_t stones){
        uint32_t a=stones,b=stones>>1,c=stones>>2,d=stones>>3,e=stones>>4;
        return (b&c&d&e)|((a&c&d&e)<<1)|((a&b&d&e)<<2)|((a&b&c&e)<<3)|((a&b&c&d)<<4);
    }
    void refresh(int i){
        auto& l=lines[i];uint32_t empty=l.valid&~(l.stones[0]|l.stones[1]);
        for(int c=0;c<2;++c){
            l.wins[c]=holes(l.stones[c])&empty;
            uint64_t bit=uint64_t(1)<<(i%64);
            if(l.wins[c])active[c][i/64]|=bit;else active[c][i/64]&=~bit;
        }
    }
    void update(int m,int side,bool add){
        for(int d=0;d<4;++d){
            auto [i,bit]=address(m,d);auto& stones=lines[i].stones[side-1];
            if(add)stones|=bit;else stones&=~bit;
            refresh(i);
        }
    }
    // Count distinct winning squares, capped at two; crossing lines can
    // point to the same square and must not be mistaken for a double threat.
    std::array<int,2> firstTwo(int side)const{
        std::array<int,2> result{-1,-1};
        for(int w=0;w<3;++w) for(uint64_t bits=active[side-1][w];bits;bits&=bits-1){
            int i=w*64+std::countr_zero(bits);
            for(uint32_t holes=lines[i].wins[side-1];holes;holes&=holes-1){
                int m=square(i,std::countr_zero(holes));
                if(result[0]<0)result[0]=m;
                else if(result[0]!=m){result[1]=m;return result;}
            }
        }
        return result;
    }
};
struct Search {
    using Clock=std::chrono::steady_clock;
    enum Bound:uint8_t{EMPTY,EXACT,LOWER,UPPER};
    struct Entry {uint64_t key=0;int score=0;int16_t move=-1;int8_t depth=0;Bound bound=EMPTY;};
    State s;ImmediateThreats immediate;uint64_t nodes=0,limit=0;bool stopped=false;int completedDepth=0;
    const std::atomic_bool* cancel=nullptr;Clock::time_point start=Clock::now(),deadline=Clock::time_point::max();
    std::array<std::array<int,32>,32> pv{};std::array<int,32> lengths{};
    std::array<std::array<int,2>,32> killers{};
    std::array<std::array<int,MAX>,2> history{};
    std::vector<Entry> tt;uint64_t key=0;
    SearchOptions opt;uint64_t ttHits=0,ttCuts=0,pvsResearch=0,lmrReductions=0,nullAttempts=0,nullCuts=0,vcfNodes=0,vctNodes=0,vcfWins=0,vctWins=0;
    static uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
    static const auto& keys(){
        static const auto a=[](){std::array<std::array<uint64_t,2>,MAX> k{};for(int i=0;i<MAX;++i)for(int c=0;c<2;++c)k[i][c]=mix(uint64_t(2*i+c));return k;}();return a;
    }
    static uint64_t sideKey(){return mix(10000);}
    static uint64_t hash(const Board& b){
        uint64_t h=mix(20000+b.n);if(b.side()==2)h^=sideKey();
        for(int i=0;i<b.n*b.n;++i)if(b.a[i])h^=keys()[i][b.a[i]-1];
        return h;
    }
    explicit Search(Board b,const Model& m,uint64_t l,uint64_t millis=0,const std::atomic_bool* c=nullptr,SearchOptions options={}):s(b,m),immediate(b),limit(l),cancel(c),key(hash(b)),opt(options){
        if(millis)deadline=start+std::chrono::milliseconds(millis);
        for(auto& k:killers)k.fill(-1);
        if(opt.tt){size_t n=64;while(n<std::min<uint64_t>(l,65536))n*=2;tt.resize(n);}
    }
    void move(int m){int side=s.b.side();key^=keys()[m][side-1]^sideKey();immediate.update(m,side,true);s.move(m);}
    void undo(int m){int side=s.b.a[m];key^=keys()[m][side-1]^sideKey();immediate.update(m,side,false);s.undo(m);}
    void pass(){s.b.flipped=!s.b.flipped;key^=sideKey();}
    bool stop(){return stopped=stopped||(cancel&&cancel->load(std::memory_order_relaxed))||nodes>=limit||(deadline!=Clock::time_point::max()&&(nodes&63u)==0&&Clock::now()>=deadline);}
    static int toTT(int score,int level){return score>=WIN-64?score+level:score<=-WIN+64?score-level:score;}
    static int fromTT(int score,int level){return score>=WIN-64?score-level:score<=-WIN+64?score+level:score;}
    // A move participating in a possible five with at least three friendly
    // stones (including the new stone) is treated as tactical, even with gaps.
    static bool tactical(const Board& b,int m,int c){
        int x=m%b.n,y=m/b.n;
        for(int d=0;d<4;++d)for(int start=-4;start<=0;++start){
            int friendly=1;bool clear=true;
            for(int k=start;k<start+5;++k)if(k){
                int q=b.get(x+k*DX[d],y+k*DY[d]);if(q==3||q==3-c){clear=false;break;}friendly+=q==c;
            }
            if(clear&&friendly>=3)return true;
        }return false;
    }
    bool quiet(int m)const{return !tactical(s.b,m,1)&&!tactical(s.b,m,2);}
    std::vector<int> order(const std::array<bool,MAX>* blocked=nullptr){
        auto v=s.b.candidates();if(blocked){v.erase(std::remove_if(v.begin(),v.end(),[&](int i){return (*blocked)[i];}),v.end());if(v.empty())for(int i=0;i<s.b.n*s.b.n;++i)if(s.b.legal(i)&&!(*blocked)[i])v.push_back(i);}
        int c=s.b.side(),o=3-c;for(int m:v)if(s.b.win(m,c))return {m};std::vector<int> forced;for(int m:v)if(s.b.win(m,o))forced.push_back(m);if(!forced.empty())return forced;
        std::vector<std::pair<double,int>> rank;rank.reserve(v.size());for(int m:v)rank.push_back({heuristic(s.b,m,c)+0.8*heuristic(s.b,m,o)+20*s.model.rank(s.b,m,c),m});std::sort(rank.begin(),rank.end(),std::greater<>());v.clear();for(auto p:rank)v.push_back(p.second);return v;
    }
    void cutoff(int m,int depth,int level,int side){
        if(!opt.ordering)return;
        if(killers[level][0]!=m){killers[level][1]=killers[level][0];killers[level][0]=m;}
        int& h=history[side-1][m];int bonus=std::min(1024,depth*depth*16);h+=bonus-h*bonus/16384;
    }
    void save(int depth,int level,int score,int move,Bound bound){
        if(tt.empty()||s.b.flipped)return;
        auto& e=tt[key&(tt.size()-1)];
        if(e.bound==EMPTY||e.key==key||depth>=e.depth){if(e.key==key&&e.depth>depth&&e.bound==EXACT)return;e={key,toTT(score,level),int16_t(move),int8_t(depth),bound};}
    }
    int negamax(int depth,int alpha,int beta,int level,bool allowNull=true){
        lengths[level]=0;if(stop())return s.eval();++nodes;
        if(s.b.ply==s.b.n*s.b.n)return 0;
        if(depth<=0||level>=30){
            // Tactical leaf: resolve immediate wins before static evaluation.
            // A single enemy winning square forces a defense; continue until
            // quiet (or the existing hard ply/node/time limit is reached).
            const int side=s.b.side();
            auto own=immediate.firstTwo(side);
            if(own[0]>=0){pv[level][0]=own[0];lengths[level]=1;return WIN-level;}
            auto enemy=immediate.firstTwo(3-side);
            if(enemy[1]>=0){
                if(level<30){pv[level][0]=enemy[0];pv[level][1]=enemy[1];lengths[level]=2;}
                return -WIN+level+1;
            }
            if(enemy[0]>=0&&level<30){
                int m=enemy[0];move(m);int score=-negamax(0,-beta,-alpha,level+1,allowNull);undo(m);
                if(stopped)return 0;
                pv[level][0]=m;lengths[level]=1+lengths[level+1];
                for(int j=0;j<lengths[level+1];++j)pv[level][j+1]=pv[level+1][j];
                return score;
            }
            return s.eval();
        }
        const int originalAlpha=alpha;const bool pvNode=beta-alpha>1;int ttMove=-1;
        if(!tt.empty()&&!s.b.flipped){const auto& e=tt[key&(tt.size()-1)];
            if(e.bound!=EMPTY&&e.key==key){++ttHits;ttMove=e.move;int score=fromTT(e.score,level);
                // Do not truncate displayed principal variations at PV nodes.
                if(allowNull&&!pvNode&&e.depth>=depth&&(e.bound==EXACT||(e.bound==LOWER&&score>=beta)||(e.bound==UPPER&&score<=alpha))){++ttCuts;return score;}
            }
        }
        auto moves=order();if(moves.empty())return 0;int side=s.b.side();
        // Null move is a virtual side flip, never a legal recorded action.
        // Only quiet non-PV nodes with a comfortable static margin qualify;
        // require a real-move reduced-depth verification before cutting.
        if(opt.nullMove&&allowNull&&!s.b.flipped&&!pvNode&&depth>=5&&s.b.ply>=8&&s.b.n*s.b.n-s.b.ply>=10&&
           std::abs(beta)<9000&&s.eval()>=beta+120&&moves.size()>1&&
           std::all_of(moves.begin(),moves.end(),[&](int m){return quiet(m);})){
            ++nullAttempts;pass();int x=-negamax(depth-3,-beta,1-beta,level+1,false);pass();
            if(stopped)return 0;
            if(x>=beta&&std::abs(x)<WIN-64){
                int verified=negamax(depth-2,beta-1,beta,level,false);if(stopped)return 0;
                if(verified>=beta&&std::abs(verified)<WIN-64){++nullCuts;return verified;}
                lengths[level]=0;
            }
        }
        bool forced=moves.size()==1||s.b.win(moves.front(),3-side);
        if(moves.size()>12)moves.resize(12);
        if(opt.ordering&&moves.size()>1){
            auto priority=[&](int m){return (m==ttMove?1000000:0)+(m==killers[level][0]?50000:m==killers[level][1]?25000:0)+history[side-1][m];};
            std::stable_sort(moves.begin(),moves.end(),[&](int a,int b){return priority(a)>priority(b);});
        }
        int best=-WIN,bestMove=-1,k=0;
        for(int m:moves){int x;bool isQuiet=!forced&&depth>=3&&k>=4&&opt.lmr&&quiet(m);
            if(s.b.win(m,side)){x=WIN-level;lengths[level+1]=0;}
            else{
                move(m);
                if(k==0||!opt.pvs)x=-negamax(depth-1,-beta,-alpha,level+1,allowNull);
                else{
                    int reduce=isQuiet&&!pvNode&&m!=ttMove&&m!=killers[level][0]&&m!=killers[level][1]?1:0;
                    if(reduce)++lmrReductions;
                    x=-negamax(depth-1-reduce,-alpha-1,-alpha,level+1,allowNull);
                    if(!stopped&&reduce&&x>alpha)x=-negamax(depth-1,-alpha-1,-alpha,level+1,allowNull);
                    if(!stopped&&x>alpha&&x<beta){++pvsResearch;x=-negamax(depth-1,-beta,-alpha,level+1,allowNull);}
                }
                undo(m);if(stopped)return 0;
            }
            ++k;
            if(x>best){best=x;bestMove=m;pv[level][0]=m;lengths[level]=1+lengths[level+1];for(int j=0;j<lengths[level+1];++j)pv[level][j+1]=pv[level+1][j];}
            alpha=std::max(alpha,x);if(alpha>=beta||x>=WIN-level){if(!forced)cutoff(m,depth,level,side);break;}
        }
        save(depth,level,best,bestMove,best>=beta?LOWER:best<=originalAlpha?UPPER:EXACT);return best;
    }
    std::vector<RootLine> root(int maxdepth=6,const std::array<bool,MAX>* blocked=nullptr,int maxRootMoves=0,bool singlePV=false){
        auto moves=order(blocked);if(maxRootMoves>0&&moves.size()>size_t(maxRootMoves))moves.resize(maxRootMoves);if(moves.empty())return {};std::vector<RootLine> result={{moves[0],s.eval(),{moves[0]},0}};
        // Reserve enough nodes for the initial full-window root pass.
        // At 512-node selfplay budgets only VCF runs; VCT gets a bounded
        // allocation on larger searches. Proof nodes count against the
        // same total node limit; unresolved attempts never set a mate score.
        if(opt.threats&&!s.b.win(moves[0],s.b.side())&&limit>uint64_t(moves.size()+8)&&!stop()){
            uint64_t reserve=uint64_t(moves.size()+1),budget=std::min<uint64_t>(512,std::min(limit/8,limit-reserve));
            if(budget>=8&&threat::plausible(s.b,4)){
                threat::Solver solver(s.b,budget,deadline,cancel);auto p=solver.attack(13,false,blocked);nodes+=solver.nodes;vcfNodes+=solver.nodes;
                if(p.won){++vcfWins;completedDepth=1;return {{p.pv.front(),WIN-int(p.pv.size())+1,std::move(p.pv),solver.nodes}};}
            }
            if(limit>=2048&&!stop()&&limit-nodes>reserve&&threat::plausible(s.b,3)){
                budget=std::min<uint64_t>(2048,std::min(limit/4,limit-nodes-reserve));
                threat::Solver solver(s.b,budget,deadline,cancel);auto p=solver.attack(9,true,blocked);nodes+=solver.nodes;vctNodes+=solver.nodes;
                if(p.won){++vctWins;completedDepth=1;return {{p.pv.front(),WIN-int(p.pv.size())+1,std::move(p.pv),solver.nodes}};}
            }
        }
        maxdepth=std::clamp(maxdepth,1,30);
        for(int d=1;d<=maxdepth&&!stop();++d){
            std::vector<RootLine> r;
            for(int m:moves){
                auto before=nodes;int c=s.b.side();
                if(s.b.win(m,c)){r={{m,WIN,{m},0}};break;}
                move(m);int sc;
                // Real games only need the best root move. Probe other moves
                // with a null window and re-search challengers. Training and
                // reanalysis keep exact full-window MultiPV labels.
                if(singlePV&&opt.pvs&&!r.empty()){
                    int best=r.front().score;
                    sc=-negamax(d-1,-best-1,-best,1);
                    if(!stopped&&sc>best){++pvsResearch;sc=-negamax(d-1,-WIN,WIN,1);}
                }else sc=-negamax(d-1,-WIN,WIN,1);
                undo(m);if(stopped)break;
                if(singlePV&&!r.empty()&&sc<=r.front().score)continue;
                RootLine l{m,sc,{m},nodes-before};
                for(int j=0;j<lengths[1];++j)l.pv.push_back(pv[1][j]);
                if(singlePV&&!r.empty())r.front()=std::move(l);else r.push_back(std::move(l));
                if(singlePV&&r.front().score>=WIN)break;
            }
            if(stopped)break;
            if(!r.empty()){
                completedDepth=d;
                if(singlePV){
                    // Keep every eligible candidate in the next iteration;
                    // only the best move's exact score is published.
                    auto it=std::find(moves.begin(),moves.end(),r.front().move);
                    if(it!=moves.end())std::rotate(moves.begin(),it,it+1);
                }else{
                    std::stable_sort(r.begin(),r.end(),[](const auto& a,const auto& b){return a.score>b.score;});
                    moves.clear();for(const auto& p:r)moves.push_back(p.move);
                }
                result=std::move(r);
                if(result[0].score>=WIN-30)break;
            }
        }
        return result;
    }
};
