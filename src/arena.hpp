#pragma once

namespace league {
std::string readText(const fs::path& p){
    std::ifstream f(p);if(!f)throw std::runtime_error("cannot read "+p.string());
    return {std::istreambuf_iterator<char>(f),{}};
}
void publish(const fs::path& p,const std::string& content){
    if(fs::exists(p))throw std::runtime_error("refusing to overwrite "+p.string());
    auto tmp=p;tmp+=".partial";std::ofstream f(tmp,std::ios::trunc);f<<content;f.close();
    if(!f)throw std::runtime_error("cannot write "+tmp.string());
    fs::rename(tmp,p);
}
void bindManifest(const fs::path& dir,const std::string& content){
    fs::create_directories(dir);auto p=dir/"manifest.txt";
    if(fs::exists(p)){if(readText(p)!=content)throw std::runtime_error("manifest differs: "+dir.string());}
    else{
        for(auto& e:fs::directory_iterator(dir))
            if(e.path().filename()!="manifest.txt.partial")throw std::runtime_error("nonempty run without manifest: "+dir.string());
        publish(p,content);
    }
}
void copyModel(const fs::path& src,const fs::path& dst){
    Model check;check.load(src);
    if(fs::exists(dst))throw std::runtime_error("refusing to overwrite model "+dst.string());
    if(!dst.parent_path().empty())fs::create_directories(dst.parent_path());
    auto tmp=dst;tmp+=".partial";fs::copy_file(src,tmp,fs::copy_options::overwrite_existing);
    fs::rename(tmp,dst);
}
struct Config{
    fs::path champion,candidate,out;
    int games=400,workers=6,size=15,depth=6,width=24,openingMin=2,openingMax=6;
    uint64_t nodes=2048,seed=42;
    float threshold=.55f;
};
void validate(const Config& c){
    if(c.champion.empty()||c.candidate.empty()||c.out.empty()||c.games<2||c.games%2||
       (c.size!=15&&c.size!=19)||c.nodes<=uint64_t(c.width)||c.openingMin>c.openingMax)
        throw std::runtime_error("arena requires two models, output, even game count, valid board/opening and nodes > root-width");
}
std::string manifest(const Config& c){
    std::ostringstream s;
    s<<"PFARENA4 "<<sp::fingerprint(c.champion)<<' '<<sp::fingerprint(c.candidate)<<' '
     <<c.games<<' '<<c.size<<' '<<c.depth<<' '<<c.width<<' '<<c.openingMin<<' '<<c.openingMax<<' '
     <<c.nodes<<' '<<c.seed<<' '<<std::setprecision(9)<<c.threshold<<'\n';
    return s.str();
}
Config loadManifest(const fs::path& dir,const fs::path& champion,const fs::path& candidate){
    Config c;c.out=dir;c.champion=champion;c.candidate=candidate;
    std::istringstream in(readText(dir/"manifest.txt"));std::string tag,extra;uint64_t h1,h2;
    if(!(in>>tag>>h1>>h2>>c.games>>c.size>>c.depth>>c.width>>c.openingMin>>c.openingMax>>c.nodes>>c.seed>>c.threshold)||
       (tag!="PFARENA1"&&tag!="PFARENA2"&&tag!="PFARENA3"&&tag!="PFARENA4")||(in>>extra)||c.games>1000000||c.depth<1||c.depth>30||c.width<1||c.width>MAX||
       c.openingMin<0||c.openingMax>8||!std::isfinite(c.threshold)||c.threshold<.5f||c.threshold>1.f)
        throw std::runtime_error("invalid arena manifest");
    validate(c);
    if(h1!=sp::fingerprint(champion)||h2!=sp::fingerprint(candidate))throw std::runtime_error("arena model fingerprints differ");
    return c;
}
std::vector<int> opening(const Config& c,int pair){
    auto rng=std::mt19937_64(sp::seedGame(c.seed,pair));Board b;b.n=c.size;std::vector<int> h;
    int count=std::uniform_int_distribution<int>(c.openingMin,c.openingMax)(rng);
    for(int i=0;i<count;++i){
        auto v=b.candidates();
        v.erase(std::remove_if(v.begin(),v.end(),[&](int m){return b.win(m,b.side());}),v.end());
        int m=v[std::uniform_int_distribution<size_t>(0,v.size()-1)(rng)];b.play(m);h.push_back(m);
    }return h;
}
struct Game {int winner=0;std::vector<int> moves;};
using Pair=std::array<Game,2>;
fs::path pairPath(const Config& c,int id){
    std::ostringstream s;s<<"pair-"<<std::setw(6)<<std::setfill('0')<<id<<".pfa";return c.out/s.str();
}
Game readGame(std::istringstream& in,const Config& c,const std::vector<int>& prefix){
    Game g;int n=0;if(!(in>>g.winner>>n)||g.winner<0||g.winner>2||n<=int(prefix.size())||n>c.size*c.size)
        throw std::runtime_error("invalid arena game header");
    Board b;b.n=c.size;int winner=0;
    for(int k=0,m=0;k<n;++k){
        if(!(in>>m)||!b.legal(m)||winner||(k<int(prefix.size())&&m!=prefix[k]))throw std::runtime_error("invalid arena game history");
        if(b.win(m,b.side()))winner=b.side();
        b.play(m);g.moves.push_back(m);
    }
    if(winner!=g.winner||(!winner&&b.ply!=c.size*c.size))throw std::runtime_error("invalid arena terminal result");
    return g;
}
Pair readPair(const Config& c,int id){
    std::istringstream in(readText(pairPath(c,id)));std::string tag,extra;int index;
    if(!(in>>tag>>index)||tag!="PFPAIR1"||index!=id)throw std::runtime_error("invalid arena pair identity");
    auto h=opening(c,id);Pair p={readGame(in,c,h),readGame(in,c,h)};
    if(in>>extra)throw std::runtime_error("extra arena fields");
    return p;
}
Game playGame(const Config& c,const Model& black,const Model& white,const std::vector<int>& prefix,std::atomic_bool& stop){
    Board b;b.n=c.size;Game g;g.moves=prefix;for(int m:prefix)b.play(m);
    while(b.ply<b.n*b.n){
        if(stop)throw std::runtime_error("arena cancelled");
        int side=b.side();Search search(b,side==1?black:white,c.nodes,0,&stop);
        auto lines=search.root(c.depth,nullptr,c.width,true);
        if(stop||lines.empty()||search.completedDepth<1)throw std::runtime_error("arena search incomplete");
        int m=lines.front().move;bool won=b.win(m,side);b.play(m);g.moves.push_back(m);
        if(won){g.winner=side;break;}
    }return g;
}
Pair playPair(const Config& c,int id,const Model& champion,const Model& candidate,std::atomic_bool& stop){
    if(fs::exists(pairPath(c,id)))return readPair(c,id);
    auto h=opening(c,id);Pair p={playGame(c,candidate,champion,h,stop),playGame(c,champion,candidate,h,stop)};
    std::ostringstream s;s<<"PFPAIR1 "<<id<<'\n';
    for(auto& g:p){s<<g.winner<<' '<<g.moves.size();for(int m:g.moves)s<<' '<<m;s<<'\n';}
    publish(pairPath(c,id),s.str());return p;
}
struct Result{
    int wins=0,losses=0,draws=0,pairs=0;
    double score()const{return (wins+.5*draws)/(wins+losses+draws);}
    void add(const Pair& p){++pairs;for(int i=0;i<2;++i){int w=p[i].winner;if(!w)++draws;else if(w==i+1)++wins;else ++losses;}}
};
double elo(double p){if(p<=0)return -std::numeric_limits<double>::infinity();if(p>=1)return std::numeric_limits<double>::infinity();return 400*std::log10(p/(1-p));}
bool passed(const Config& c,const Result& r){return r.pairs==c.games/2&&r.score()+1e-7>=c.threshold;}
std::string summary(const Config& c,const Result& r){
    // Distribution-free two-sided 95% Hoeffding interval on independent paired scores in [0,1].
    double s=r.score(),margin=std::sqrt(std::log(40.)/(2*r.pairs)),lo=std::max(0.,s-margin),hi=std::min(1.,s+margin);
    std::ostringstream o;o<<std::fixed<<std::setprecision(6)
      <<"wins "<<r.wins<<" losses "<<r.losses<<" draws "<<r.draws<<" pairs "<<r.pairs<<'\n'
      <<"score "<<s<<" threshold "<<c.threshold<<" elo "<<elo(s)<<'\n'
      <<"score_ci95 "<<lo<<' '<<hi<<" elo_ci95 "<<elo(lo)<<' '<<elo(hi)<<'\n'
      <<"promote "<<(passed(c,r)?"true":"false")<<'\n';return o.str();
}
Result collect(const Config& c){Result r;for(int i=0;i<c.games/2;++i)r.add(readPair(c,i));return r;}
Result arena(Config c){
    validate(c);Model a,b;a.load(c.champion);b.load(c.candidate);
    bindManifest(c.out,manifest(c));int count=c.games/2;std::atomic<int> next{0};std::atomic_bool stop{false};
    std::mutex mu;std::condition_variable cv;std::exception_ptr error;Result r;int active=std::min(c.workers,count);
    std::vector<std::jthread> pool;pool.reserve(active);
    int workers=active;
    for(int i=0;i<workers;++i)pool.emplace_back([&]{
        try{while(!stop){int id=next++;if(id>=count)break;auto p=playPair(c,id,a,b,stop);
            {std::lock_guard lock(mu);r.add(p);}cv.notify_one();}}
        catch(...){std::lock_guard lock(mu);if(!error)error=std::current_exception();stop=true;}
        {std::lock_guard lock(mu);--active;}cv.notify_one();
    });
    {std::unique_lock lock(mu);while(active){
        cv.wait_for(lock,std::chrono::seconds(2),[&]{return !active;});
        std::cout<<"Arena "<<2*r.pairs<<'/'<<c.games<<" | W/L/D "<<r.wins<<'/'<<r.losses<<'/'<<r.draws<<" | active "<<active<<'\n'<<std::flush;
    }}
    for(auto& t:pool)t.join();
    if(error)std::rethrow_exception(error);
    if(r.pairs!=count)throw std::runtime_error("arena incomplete");
    auto s=summary(c,r);auto p=c.out/"summary.txt";
    if(fs::exists(p)){if(readText(p)!=s)throw std::runtime_error("arena summary disagrees with games");}
    else publish(p,s);
    std::cout<<s<<std::flush;return r;
}
int arena_cli(int argc,char** argv){
    Config c;for(int i=2;i<argc;++i){
        std::string a=argv[i];if(a=="--help"){std::cout<<"arena --champion FILE --candidate FILE --out DIR [--games 400 --workers 6 --nodes 2048 --root-width 24 --depth 6 --size 15 --opening-min 2 --opening-max 6 --threshold .55 --seed 42]\n";return 0;}
        auto v=cli_arg(argc,argv,i);
        if(a=="--champion")c.champion=v;else if(a=="--candidate")c.candidate=v;else if(a=="--out")c.out=v;
        else if(a=="--games")c.games=cli_int(v,2,1000000);else if(a=="--workers")c.workers=cli_int(v,1,256);
        else if(a=="--nodes")c.nodes=cli_num(v);else if(a=="--root-width")c.width=cli_int(v,1,MAX);
        else if(a=="--depth")c.depth=cli_int(v,1,30);else if(a=="--size")c.size=cli_int(v,15,19);
        else if(a=="--opening-min")c.openingMin=cli_int(v,0,8);else if(a=="--opening-max")c.openingMax=cli_int(v,0,8);
        else if(a=="--threshold")c.threshold=cli_float(v,.5,1);else if(a=="--seed")c.seed=cli_num(v);
        else throw std::runtime_error("unknown arena option "+a);
    }arena(c);return 0;
}
int promote_cli(int argc,char** argv){
    fs::path champion,candidate,dir,out;
    for(int i=2;i<argc;++i){std::string a=argv[i];if(a=="--help"){std::cout<<"promote --champion FILE --candidate FILE --arena DIR --out NEW_MODEL\n";return 0;}auto v=cli_arg(argc,argv,i);
        if(a=="--champion")champion=v;else if(a=="--candidate")candidate=v;else if(a=="--arena")dir=v;else if(a=="--out")out=v;else throw std::runtime_error("unknown promote option "+a);}
    if(champion.empty()||candidate.empty()||dir.empty()||out.empty())throw std::runtime_error("promote requires champion, candidate, arena, out");
    auto c=loadManifest(dir,champion,candidate);auto r=collect(c);
    if(readText(dir/"summary.txt")!=summary(c,r))throw std::runtime_error("arena summary mismatch");
    if(!passed(c,r)){std::cout<<"Promotion rejected: champion unchanged\n";return 2;}
    copyModel(candidate,out);std::cout<<"Promoted candidate to "<<out.string()<<'\n';return 0;
}
} // namespace league
