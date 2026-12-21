#pragma once
// Reanalysis uses existing histories/outcomes, replacing only the candidate
// score list with a genuine new search. No target is invented for omitted moves.
namespace reanalysis {
struct Config {
    fs::path model,input,out;uint64_t nodes=16384,seed=42;int depth=10,width=24,top=4,workers=6,stride=1,files=0,minDepth=1;float ratio=0;
};
struct Stats {uint64_t scanned=0,written=0,skipped=0,depthSum=0,tooShallow=0,proofs=0;};
struct Selection {uint64_t rows=0,quota=0,seed=0;};
uint64_t rowCount(const fs::path& p){std::ifstream f(p);if(!f)throw std::runtime_error("cannot count PF2 rows");std::string line;uint64_t n=0;while(std::getline(f,line))if(!line.empty())++n;if(f.bad())throw std::runtime_error("cannot count PF2 rows");return n;}
std::string encode(const std::string& original,const Row& r,const std::vector<RootLine>& lines,int top){
    std::istringstream in(original);std::string tag;int size,ply,outcome;uint64_t game;
    in>>tag>>size>>game>>outcome>>ply;
    std::ostringstream o;o<<"PF2 "<<size<<' '<<game<<' '<<outcome<<' '<<ply;
    for(int i=0,m;i<ply;++i){in>>m;o<<' '<<m;}
    std::vector<std::pair<int,int>> pv;
    for(auto& l:lines){if(int(pv.size())<top||l.move==r.played)pv.push_back({l.move,std::clamp(l.score,-10000,10000)});}
    if(!std::any_of(pv.begin(),pv.end(),[&](auto p){return p.first==r.played;}))return {};
    o<<' '<<r.played<<' '<<pv.size();for(auto [m,v]:pv)o<<' '<<m<<' '<<v;o<<'\n';return o.str();
}
Stats shard(const Config& c,const Model& model,const fs::path& path,std::atomic_bool& stop,Selection selection={}){
    auto out=c.out/path.filename();Stats s;
    if(fs::exists(out)){
        std::ifstream f(out);if(!f)throw std::runtime_error("cannot read completed reanalysis shard");std::string line;while(std::getline(f,line)){if(!parse(line).selfplay)throw std::runtime_error("invalid completed reanalysis shard");++s.written;}if(f.bad()||(c.ratio&&s.written>selection.quota))throw std::runtime_error("invalid completed reanalysis shard size");return s;
    }
    std::ifstream f(path);if(!f)throw std::runtime_error("cannot read PF2 source");
    auto tmp=out;tmp+=".partial";std::ofstream o(tmp);if(!o)throw std::runtime_error("cannot write reanalysis shard");
    std::string line;uint64_t i=0,left=selection.rows,quota=selection.quota;std::mt19937_64 rng(selection.seed);
    while(std::getline(f,line)){
        if(stop)throw std::runtime_error("reanalysis cancelled");
        if(line.empty())continue;
        if(c.ratio){
            if(!left)throw std::runtime_error("PF2 source row count changed");
            // Uniform sampling without replacement inside each shard; global
            // per-shard quotas sum to exactly the requested search budget.
            bool take=quota&&(quota==left||std::uniform_int_distribution<uint64_t>(0,left-1)(rng)<quota);
            --left;if(!take)continue;--quota;
        }else if(i++%uint64_t(c.stride))continue;
        auto r=parse(line);if(!r.selfplay)throw std::runtime_error("expected PF2");
        ++s.scanned;Search search(r.b,model,c.nodes,0,&stop);auto lines=search.root(c.depth,nullptr,c.width);
        if(stop)throw std::runtime_error("reanalysis cancelled");
        bool proof=!lines.empty()&&(search.vcfWins||search.vctWins||r.b.win(lines.front().move,r.b.side()));
        bool deep=search.completedDepth>=c.minDepth||(proof&&search.completedDepth>0);
        s.depthSum+=search.completedDepth;s.proofs+=proof;if(!deep)++s.tooShallow;
        auto encoded=deep?encode(line,r,lines,c.top):std::string{};
        if(encoded.empty()){++s.skipped;continue;}
        o<<encoded;++s.written;
    }
    o.close();if(f.bad()||!o||(c.ratio&&(left||quota||s.scanned!=selection.quota)))throw std::runtime_error("reanalysis I/O failed");
    fs::rename(tmp,out);return s;
}
int cli(int argc,char** argv){
    Config c;bool explicitStride=false;for(int i=2;i<argc;++i){
        std::string a=argv[i];if(a=="--help"){std::cout<<"reanalyze --model FILE --input PF2_DIR --out DIR [--nodes 16384 --depth 10 --min-depth 1 --root-width 24 --top 4 --workers 6 --stride 1 | --ratio 0.5 --files 0 --seed 42]\n";return 0;}
        auto v=cli_arg(argc,argv,i);if(a=="--model")c.model=v;else if(a=="--input")c.input=v;else if(a=="--out")c.out=v;
        else if(a=="--nodes")c.nodes=cli_num(v);else if(a=="--depth")c.depth=cli_int(v,1,30);else if(a=="--min-depth")c.minDepth=cli_int(v,1,30);else if(a=="--root-width")c.width=cli_int(v,1,MAX);
        else if(a=="--top")c.top=cli_int(v,1,MAX);else if(a=="--workers")c.workers=cli_int(v,1,256);else if(a=="--stride"){c.stride=cli_int(v,1,MAX);explicitStride=true;}else if(a=="--ratio"){c.ratio=cli_float(v,0,1);if(!c.ratio)throw std::runtime_error("reanalysis ratio must be positive");}
        else if(a=="--files")c.files=cli_int(v,0,1000000);else if(a=="--seed")c.seed=cli_num(v);else throw std::runtime_error("unknown reanalysis option "+a);
    }
    if(c.ratio&&explicitStride)throw std::runtime_error("choose --stride or --ratio");
    if(c.model.empty()||c.input.empty()||c.out.empty()||c.nodes<=uint64_t(c.width)||c.minDepth>c.depth||fs::weakly_canonical(c.input)==fs::weakly_canonical(c.out))
        throw std::runtime_error("invalid reanalysis settings; use distinct source and destination");
    Model model;model.load(c.model);auto files=datasetPaths(c.input,".pf2");std::mt19937_64 rng(c.seed);std::shuffle(files.begin(),files.end(),rng);
    if(c.files&&files.size()>size_t(c.files))files.resize(c.files);
    std::vector<Selection> selections(files.size());uint64_t totalRows=0,target=0;
    if(c.ratio){
        for(size_t j=0;j<files.size();++j){auto n=rowCount(files[j]);if(n>1000000000ULL-totalRows)throw std::runtime_error("ratio mode supports at most one billion source rows");totalRows+=n;selections[j].rows=n;selections[j].seed=sp::seedGame(c.seed,j);}
        if(!totalRows)throw std::runtime_error("no source positions");
        target=std::max<uint64_t>(1,uint64_t(std::llround(double(totalRows)*c.ratio)));
        uint64_t cumulative=0;for(auto& s:selections){uint64_t before=cumulative*target/totalRows;cumulative+=s.rows;s.quota=cumulative*target/totalRows-before;}
        std::cout<<"Reanalysis target "<<target<<" searched positions of "<<totalRows<<" source rows (retained count may be lower)\n"<<std::flush;
    }
    std::ostringstream manifest;manifest<<(c.ratio?"PFREANALYZE5 ":"PFREANALYZE4 ")<<sp::fingerprint(c.model)<<' '<<c.nodes<<' '<<c.depth<<' '<<c.width<<' '<<c.top<<' '<<c.stride<<' '<<c.minDepth<<'\n';
    if(c.ratio)manifest<<"ratio "<<std::setprecision(9)<<c.ratio<<" seed "<<c.seed<<" target "<<target<<'\n';
    for(size_t j=0;j<files.size();++j){auto& p=files[j];manifest<<p.filename().generic_string()<<' '<<sp::fingerprint(p);if(c.ratio)manifest<<' '<<selections[j].rows<<' '<<selections[j].quota;manifest<<'\n';}
    league::bindManifest(c.out,manifest.str());
    std::atomic<size_t> next{0},finished{0};std::atomic<uint64_t> scanned{0},written{0},skipped{0},depthSum{0},tooShallow{0},proofs{0},accounted{0};
    std::atomic_bool stop{false};std::exception_ptr error;std::mutex mu;
    int workers=std::min(c.workers,int(files.size()));std::vector<std::jthread> pool;
    auto start=Search::Clock::now();
    for(int i=0;i<workers;++i)pool.emplace_back([&]{try{
        while(!stop){size_t j=next++;if(j>=files.size())break;Stats s;if(!c.ratio||selections[j].quota)s=shard(c,model,files[j],stop,selections[j]);if(c.ratio)accounted+=selections[j].quota;scanned+=s.scanned;written+=s.written;skipped+=s.skipped;depthSum+=s.depthSum;tooShallow+=s.tooShallow;proofs+=s.proofs;auto n=++finished;
            if(n%100==0||n==files.size()){std::lock_guard lock(mu);double sec=std::max(.001,std::chrono::duration<double>(Search::Clock::now()-start).count());std::cout<<"Reanalysis "<<n<<'/'<<files.size()<<" files | new searched "<<scanned<<" | saved "<<written<<" | skipped "<<skipped<<" | "<<scanned/sec<<" pos/s";if(c.ratio)std::cout<<" | budget "<<accounted<<'/'<<target;std::cout<<'\n'<<std::flush;}
        }
    }catch(...){std::lock_guard lock(mu);if(!error)error=std::current_exception();stop=true;}});
    for(auto& t:pool)t.join();
    if(error)std::rethrow_exception(error);
    if(c.ratio){
        if(accounted!=target)throw std::runtime_error("incomplete reanalysis search budget");
        size_t expected=0,actual=0;for(auto& s:selections)expected+=s.quota!=0;
        for(auto& e:fs::directory_iterator(c.out))if(e.is_regular_file()&&e.path().extension()==".pf2")++actual;
        if(actual!=expected)throw std::runtime_error("unexpected PF2 shards outside reanalysis selection");
    }
    if(!written)throw std::runtime_error("no reanalyzed rows retained; try another search budget");
    std::cout<<"Completed reanalysis: "<<written<<" retained rows, "<<scanned<<" newly searched, "<<skipped<<" newly skipped | shallow "<<tooShallow<<" | proof/immediate "<<proofs<<" | new mean depth "<<double(depthSum)/std::max<uint64_t>(1,scanned);if(c.ratio)std::cout<<" | searched budget "<<accounted<<'/'<<target;std::cout<<'\n';return 0;
}
} // namespace reanalysis
