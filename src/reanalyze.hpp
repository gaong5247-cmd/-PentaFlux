#pragma once
// Reanalysis uses existing histories/outcomes, replacing only the candidate
// score list with a genuine new search. No target is invented for omitted moves.
namespace reanalysis {
struct Config {
    fs::path model,input,out;uint64_t nodes=16384,seed=42;int depth=10,width=24,top=4,workers=6,stride=1,files=0,minDepth=1;
};
struct Stats {uint64_t scanned=0,written=0,skipped=0,depthSum=0,tooShallow=0,proofs=0;};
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
Stats shard(const Config& c,const Model& model,const fs::path& path,std::atomic_bool& stop){
    auto out=c.out/path.filename();Stats s;
    if(fs::exists(out)){
        std::ifstream f(out);std::string line;while(std::getline(f,line)){if(!parse(line).selfplay)throw std::runtime_error("invalid completed reanalysis shard");++s.written;}return s;
    }
    std::ifstream f(path);if(!f)throw std::runtime_error("cannot read PF2 source");
    auto tmp=out;tmp+=".partial";std::ofstream o(tmp);if(!o)throw std::runtime_error("cannot write reanalysis shard");
    std::string line;uint64_t i=0;
    while(std::getline(f,line)){
        if(stop)throw std::runtime_error("reanalysis cancelled");
        if(line.empty())continue;
        if(i++%uint64_t(c.stride))continue;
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
    o.close();if(f.bad()||!o)throw std::runtime_error("reanalysis I/O failed");
    fs::rename(tmp,out);return s;
}
int cli(int argc,char** argv){
    Config c;for(int i=2;i<argc;++i){
        std::string a=argv[i];if(a=="--help"){std::cout<<"reanalyze --model FILE --input PF2_DIR --out DIR [--nodes 16384 --depth 10 --min-depth 1 --root-width 24 --top 4 --workers 6 --stride 1 --files 0 --seed 42]\n";return 0;}
        auto v=cli_arg(argc,argv,i);if(a=="--model")c.model=v;else if(a=="--input")c.input=v;else if(a=="--out")c.out=v;
        else if(a=="--nodes")c.nodes=cli_num(v);else if(a=="--depth")c.depth=cli_int(v,1,30);else if(a=="--min-depth")c.minDepth=cli_int(v,1,30);else if(a=="--root-width")c.width=cli_int(v,1,MAX);
        else if(a=="--top")c.top=cli_int(v,1,MAX);else if(a=="--workers")c.workers=cli_int(v,1,256);else if(a=="--stride")c.stride=cli_int(v,1,MAX);
        else if(a=="--files")c.files=cli_int(v,0,1000000);else if(a=="--seed")c.seed=cli_num(v);else throw std::runtime_error("unknown reanalysis option "+a);
    }
    if(c.model.empty()||c.input.empty()||c.out.empty()||c.nodes<=uint64_t(c.width)||c.minDepth>c.depth||fs::weakly_canonical(c.input)==fs::weakly_canonical(c.out))
        throw std::runtime_error("invalid reanalysis settings; use distinct source and destination");
    Model model;model.load(c.model);auto files=datasetPaths(c.input,".pf2");std::mt19937_64 rng(c.seed);std::shuffle(files.begin(),files.end(),rng);
    if(c.files&&files.size()>size_t(c.files))files.resize(c.files);
    std::ostringstream manifest;manifest<<"PFREANALYZE2 "<<sp::fingerprint(c.model)<<' '<<c.nodes<<' '<<c.depth<<' '<<c.width<<' '<<c.top<<' '<<c.stride<<' '<<c.minDepth<<'\n';
    for(auto& p:files)manifest<<p.filename().generic_string()<<' '<<sp::fingerprint(p)<<'\n';
    league::bindManifest(c.out,manifest.str());
    std::atomic<size_t> next{0},finished{0};std::atomic<uint64_t> scanned{0},written{0},skipped{0},depthSum{0},tooShallow{0},proofs{0};
    std::atomic_bool stop{false};std::exception_ptr error;std::mutex mu;
    int workers=std::min(c.workers,int(files.size()));std::vector<std::jthread> pool;
    auto start=Search::Clock::now();
    for(int i=0;i<workers;++i)pool.emplace_back([&]{try{
        while(!stop){size_t j=next++;if(j>=files.size())break;auto s=shard(c,model,files[j],stop);scanned+=s.scanned;written+=s.written;skipped+=s.skipped;depthSum+=s.depthSum;tooShallow+=s.tooShallow;proofs+=s.proofs;auto n=++finished;
            if(n%100==0||n==files.size()){std::lock_guard lock(mu);double sec=std::max(.001,std::chrono::duration<double>(Search::Clock::now()-start).count());std::cout<<"Reanalysis "<<n<<'/'<<files.size()<<" files | new searched "<<scanned<<" | saved "<<written<<" | skipped "<<skipped<<" | "<<scanned/sec<<" pos/s\n"<<std::flush;}
        }
    }catch(...){std::lock_guard lock(mu);if(!error)error=std::current_exception();stop=true;}});
    for(auto& t:pool)t.join();
    if(error)std::rethrow_exception(error);
    if(!written)throw std::runtime_error("no reanalyzed rows retained; try another search budget");
    std::cout<<"Completed reanalysis: "<<written<<" retained rows, "<<scanned<<" newly searched, "<<skipped<<" newly skipped | shallow "<<tooShallow<<" | proof/immediate "<<proofs<<" | new mean depth "<<double(depthSum)/std::max<uint64_t>(1,scanned)<<"\n";return 0;
}
} // namespace reanalysis
