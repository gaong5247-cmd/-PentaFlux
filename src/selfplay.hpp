#pragma once
#include <condition_variable>

namespace sp {
struct Config {
    fs::path model,out;
    uint64_t seed=42,nodes=512,positions=0;
    int games=64,workers=6,size=15,depth=6,width=24,maxPly=0,openingMin=2,openingMax=6,explorePlies=16,top=4;
    float temperature=150.f;
};
struct Sample {std::vector<int> history;int played=-1;std::vector<std::pair<int,int>> pv;};
struct Stats {uint64_t games=0,rows=0,black=0,white=0,draw=0,capped=0,resumed=0;};
uint64_t seedGame(uint64_t seed,uint64_t id){uint64_t z=seed+0x9e3779b97f4a7c15ULL*(id+1);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
// Non-cryptographic fingerprint used only to prevent accidental resume with a different local model.
uint64_t fingerprint(const fs::path& path){std::ifstream i(path,std::ios::binary);if(!i)throw std::runtime_error("cannot read model for fingerprint");uint64_t h=14695981039346656037ULL;char bytes[4096];while(i.read(bytes,sizeof bytes)||i.gcount()){for(std::streamsize j=0;j<i.gcount();++j){h^=static_cast<unsigned char>(bytes[j]);h*=1099511628211ULL;}}if(!i.eof())throw std::runtime_error("model fingerprint failed");return h;}
std::string manifest(const Config& c){std::ostringstream o;o<<(c.positions?"PFSELF7\n":"PFSELF6\n")<<"model_fingerprint "<<std::hex<<fingerprint(c.model)<<std::dec<<"\nseed "<<c.seed<<"\ngames "<<c.games<<"\nnodes "<<c.nodes<<"\nsize "<<c.size<<"\ndepth "<<c.depth<<"\nroot_width "<<c.width<<"\nmax_ply "<<c.maxPly<<"\nopening_min "<<c.openingMin<<"\nopening_max "<<c.openingMax<<"\nexplore_plies "<<c.explorePlies<<"\ntop "<<c.top<<"\ntemperature "<<std::setprecision(9)<<c.temperature<<'\n';if(c.positions)o<<"positions "<<c.positions<<"\nbatch_policy 1\n";return o.str();}
fs::path gamePath(const Config& c,uint64_t id){std::ostringstream f;f<<"game-"<<std::setfill('0')<<std::setw(6)<<id<<".pf2";return c.out/f.str();}
void prepare(const Config& c){fs::create_directories(c.out);auto p=c.out/"manifest.txt";auto expected=manifest(c);if(fs::exists(p)){std::ifstream in(p);std::string old((std::istreambuf_iterator<char>(in)),{});if(old!=expected)throw std::runtime_error("selfplay manifest differs: use a fresh output directory");}else{for(auto& e:fs::directory_iterator(c.out))if(e.path().extension()==".pf2")throw std::runtime_error("existing games without manifest");auto tmp=p;tmp+=".partial";std::ofstream o(tmp);o<<expected;o.close();if(!o)throw std::runtime_error("cannot write manifest");fs::rename(tmp,p);}}
// Winner is 1/2, 0 means full board draw, -1 means capped before termination.
int outcomeFor(int winner,int side){return winner<0?UNKNOWN_OUTCOME:winner==0?0:winner==side?1:-1;}
Stats resultStats(int winner,uint64_t rows,bool resumed){Stats s;s.games=1;s.rows=rows;s.black=winner==1;s.white=winner==2;s.draw=winner==0;s.capped=winner<0;s.resumed=resumed;return s;}
void add(Stats& a,const Stats& b){a.games+=b.games;a.rows+=b.rows;a.black+=b.black;a.white+=b.white;a.draw+=b.draw;a.capped+=b.capped;a.resumed+=b.resumed;}
// Validate completed games before reuse. Verify board transitions and actual terminal result.
Stats validateGame(const Config& c,uint64_t id,const fs::path& path,bool resumed){
    std::ifstream in(path);if(!in)throw std::runtime_error("cannot validate "+path.string());std::string line;std::vector<std::pair<int,int>> labels;Board previous;bool hasPrevious=false,terminal=false;int winner=-1;uint64_t rows=0;
    while(std::getline(in,line)){auto r=parse(line);if(!r.selfplay||r.game!=id||r.b.n!=c.size||r.b.ply>=c.maxPly||terminal)throw std::runtime_error("invalid game identity/state: "+path.string());if(hasPrevious&&(previous.ply!=r.b.ply||previous.a!=r.b.a))throw std::runtime_error("non-consecutive selfplay history");if(!hasPrevious&&(r.b.ply<c.openingMin||r.b.ply>c.openingMax))throw std::runtime_error("invalid opening ply count");
        int side=r.b.side();labels.push_back({side,r.outcome});bool won=r.b.win(r.played,side);r.b.play(r.played);if(won){winner=side;terminal=true;}else if(r.b.ply==r.b.n*r.b.n){winner=0;terminal=true;}previous=r.b;hasPrevious=true;++rows;
    }
    if(!rows||(!terminal&&previous.ply!=c.maxPly))throw std::runtime_error("incomplete selfplay game");
    for(auto [side,y]:labels)if(y!=outcomeFor(winner,side))throw std::runtime_error("inconsistent PF2 terminal result");
    return resultStats(winner,rows,resumed);
}
void writeGame(const Config& c,uint64_t id,const std::vector<Sample>& samples,int winner,const fs::path& file){
    fs::path tmp=file;tmp+=".partial";std::ofstream out(tmp,std::ios::trunc);if(!out)throw std::runtime_error("cannot open selfplay shard");
    for(const auto& s:samples){int side=s.history.size()%2?2:1;out<<"PF2 "<<c.size<<' '<<id<<' '<<outcomeFor(winner,side)<<' '<<s.history.size();for(int m:s.history)out<<' '<<m;out<<' '<<s.played<<' '<<s.pv.size();for(auto [m,v]:s.pv)out<<' '<<m<<' '<<v;out<<'\n';}
    out.close();if(!out)throw std::runtime_error("selfplay write failed");validateGame(c,id,tmp,false);fs::rename(tmp,file);
}
int select(const std::vector<RootLine>& lines,int ply,const Config& c,std::mt19937_64& rng){
    // Do not randomize a proven mate or forced single move. Score is not WDL.
    if(lines.size()==1||ply>=c.explorePlies||c.temperature<=0||std::abs(lines.front().score)>=WIN-30)return lines.front().move;
    size_t n=std::min<size_t>(c.top,lines.size());std::vector<double> weights(n);for(size_t i=0;i<n;++i)weights[i]=std::exp(std::max(-60.,(double(lines[i].score)-lines.front().score)/c.temperature));return lines[std::discrete_distribution<size_t>(weights.begin(),weights.end())(rng)].move;
}
Stats play(const Config& c,const Model& model,uint64_t id,std::atomic_bool& stop,std::atomic<uint64_t>& generated,std::atomic<uint64_t>& nodeCount){
    auto file=gamePath(c,id);if(fs::exists(file))return validateGame(c,id,file,true);
    std::mt19937_64 rng(seedGame(c.seed,id));Board b;b.n=c.size;std::vector<int> history;int opening=std::uniform_int_distribution<int>(c.openingMin,c.openingMax)(rng);
    for(int k=0;k<opening;++k){auto possibles=b.candidates();possibles.erase(std::remove_if(possibles.begin(),possibles.end(),[&](int m){return b.win(m,b.side());}),possibles.end());if(possibles.empty())throw std::runtime_error("unable to generate legal opening");int m=possibles[std::uniform_int_distribution<size_t>(0,possibles.size()-1)(rng)];b.play(m);history.push_back(m);}
    std::vector<Sample> samples;int winner=-1;
    while(b.ply<c.maxPly){if(stop.load(std::memory_order_relaxed))throw std::runtime_error("selfplay cancelled");Search search(b,model,c.nodes,0,&stop);auto lines=search.root(c.depth,nullptr,c.width);if(stop.load())throw std::runtime_error("selfplay cancelled");if(lines.empty()||search.completedDepth<1)throw std::runtime_error("insufficient nodes to complete root depth; raise --nodes or reduce --root-width");
        int m=select(lines,b.ply,c,rng);if(!b.legal(m))throw std::runtime_error("selfplay selected illegal move");Sample s;s.history=history;s.played=m;size_t n=std::min<size_t>(std::max(c.top,2),lines.size());for(size_t k=0;k<n;++k)s.pv.push_back({lines[k].move,std::clamp(lines[k].score,-10000,10000)});
        // select() only samples amongst top candidates, so the played move is recorded.
        samples.push_back(std::move(s));int side=b.side();bool won=b.win(m,side);b.play(m);history.push_back(m);generated.fetch_add(1,std::memory_order_relaxed);nodeCount.fetch_add(search.nodes,std::memory_order_relaxed);
        if(won){winner=side;break;}if(b.ply==b.n*b.n){winner=0;break;}
    }
    writeGame(c,id,samples,winner,file);return resultStats(winner,samples.size(),false);
}
// Batch boundaries depend only on committed game lengths, never worker count
// or completion order. Finish whole games to preserve PF2 terminal labels.
uint64_t nextBatch(const Config& c,const Stats& total){
    if(!c.positions)return uint64_t(c.games)-total.games;
    if(total.rows>=c.positions||total.games>=uint64_t(c.games))return 0;
    uint64_t remaining=c.positions-total.rows;
    uint64_t estimate=total.rows?(remaining*total.games+total.rows-1)/total.rows:(remaining+15)/16;
    return std::min<uint64_t>({32,std::max<uint64_t>(1,estimate),uint64_t(c.games)-total.games});
}
} // namespace sp

int selfplay_cli(int argc,char** argv){
    sp::Config c;bool explicitGames=false,explicitMax=false;int maxGames=1000000;for(int i=2;i<argc;++i){std::string a=argv[i];if(a=="--help"){std::cout<<"selfplay --model FILE --out DIR [--games 64 | --positions N --max-games 1000000] [--workers 6 --nodes 512 --size 15 --depth 6 --root-width 24 --max-ply N --opening-min 2 --opening-max 6 --explore-plies 16 --top 4 --temperature 150 --seed 42]\n";return 0;}auto v=cli_arg(argc,argv,i);if(a=="--model")c.model=v;else if(a=="--out")c.out=v;else if(a=="--games"){c.games=cli_int(v,1,1000000);explicitGames=true;}else if(a=="--positions"){c.positions=cli_num(v);if(!c.positions||c.positions>1000000000ULL)throw std::runtime_error("invalid position target");}else if(a=="--max-games"){maxGames=cli_int(v,1,1000000);explicitMax=true;}else if(a=="--workers")c.workers=cli_int(v,1,256);else if(a=="--nodes")c.nodes=cli_num(v);else if(a=="--size")c.size=cli_int(v,15,19);else if(a=="--depth")c.depth=cli_int(v,1,30);else if(a=="--root-width")c.width=cli_int(v,1,MAX);else if(a=="--max-ply")c.maxPly=cli_int(v,1,MAX);else if(a=="--opening-min")c.openingMin=cli_int(v,0,8);else if(a=="--opening-max")c.openingMax=cli_int(v,0,8);else if(a=="--explore-plies")c.explorePlies=cli_int(v,0,MAX);else if(a=="--top")c.top=cli_int(v,1,MAX);else if(a=="--temperature")c.temperature=cli_float(v,0,100000);else if(a=="--seed")c.seed=cli_num(v);else throw std::runtime_error("unknown selfplay option: "+a);}
    if(c.model.empty()||c.out.empty()||(c.size!=15&&c.size!=19))throw std::runtime_error("--model, --out and size 15 or 19 required");
    if(!c.maxPly)c.maxPly=c.size*c.size;
    if(c.maxPly>c.size*c.size||c.openingMin>c.openingMax||c.openingMax>=c.maxPly||c.nodes<uint64_t(c.width+1))throw std::runtime_error("invalid opening/max-ply or nodes must exceed root-width");
    if((c.positions&&explicitGames)||(!c.positions&&explicitMax))throw std::runtime_error("choose --games or --positions [--max-games]");
    if(c.positions){c.games=maxGames;if(c.positions>uint64_t(c.games)*uint64_t(c.maxPly-c.openingMin))throw std::runtime_error("position target exceeds maximum possible game rows");}
    Model model;model.load(c.model);sp::prepare(c);c.workers=std::min(c.workers,c.games);
    std::cout<<"PentaFlux selfplay: ";if(c.positions)std::cout<<c.positions<<" target positions (whole games, max "<<c.games<<" games), ";else std::cout<<c.games<<" games, ";
    std::cout<<c.workers<<" CPU workers, "<<c.nodes<<" nodes/move, root-width "<<c.width<<"\n"<<std::flush;
    std::atomic<uint64_t> generated{0},nodes{0};std::atomic_bool stop{false};std::mutex mu;std::condition_variable cv,progress;sp::Stats total;std::exception_ptr error;int active=c.workers;
    uint64_t next=0,end=sp::nextBatch(c,total);bool finished=false;
    auto start=std::chrono::steady_clock::now();std::vector<std::jthread> pool;pool.reserve(c.workers);
    for(int w=0;w<c.workers;++w)pool.emplace_back([&]{try{
        while(true){
            uint64_t id;
            {std::unique_lock lock(mu);cv.wait(lock,[&]{return stop||finished||next<end;});if(stop||finished)break;id=next++;}
            auto s=sp::play(c,model,id,stop,generated,nodes);
            {std::lock_guard lock(mu);sp::add(total,s);
                if(total.games==end){uint64_t count=sp::nextBatch(c,total);if(count)end+=count;else finished=true;cv.notify_all();}}
        }
    }catch(...){std::lock_guard lock(mu);if(!error)error=std::current_exception();stop=true;}{std::lock_guard lock(mu);--active;}cv.notify_all();progress.notify_one();});
    {std::unique_lock lock(mu);while(active){progress.wait_for(lock,std::chrono::seconds(5));double secs=std::max(.001,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());std::cout<<"PF2 games "<<total.games;if(!c.positions)std::cout<<'/'<<c.games;std::cout<<" | saved "<<total.rows;if(c.positions)std::cout<<'/'<<c.positions;std::cout<<" rows | searched "<<generated.load()<<" new positions | "<<std::fixed<<std::setprecision(1)<<generated.load()/secs<<" pos/s | "<<nodes.load()/secs<<" n/s | B/W/D/C "<<total.black<<'/'<<total.white<<'/'<<total.draw<<'/'<<total.capped<<" | active "<<active<<'\n'<<std::flush;}}
    for(auto& t:pool)t.join();
    if(error)std::rethrow_exception(error);
    if(c.positions?total.rows<c.positions:total.games!=uint64_t(c.games))throw std::runtime_error("selfplay target not reached (game cap exhausted)");
    // No unrelated PF2 shards may leak into a training directory.
    if(c.positions){uint64_t actual=0;for(auto& e:fs::directory_iterator(c.out))if(e.is_regular_file()&&e.path().extension()==".pf2")++actual;if(actual!=total.games)throw std::runtime_error("unexpected PF2 shards outside completed game prefix");}
    std::cout<<"Completed "<<total.games<<" games, "<<total.rows<<" validated PF2 rows, "<<total.resumed<<" resumed; capped games: "<<total.capped;
    if(c.positions)std::cout<<" | target "<<c.positions<<" | overshoot "<<total.rows-c.positions;
    std::cout<<'\n';return 0;
}
