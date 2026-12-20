#pragma once
// PF1 remains compatible with Rapfi's root-score labels. PF2 additionally
// stores game identity, played move, and eventual result from side-to-move POV.
constexpr int UNKNOWN_OUTCOME=2;
struct Row {
    Board b;
    uint64_t game=0;
    int outcome=UNKNOWN_OUTCOME, played=-1;
    bool selfplay=false;
    std::vector<std::pair<int,int>> pv;
};
Row parse(const std::string& line){
    std::istringstream in(line);std::string tag;Row r;int ply=0,n=0;
    if(!(in>>tag>>r.b.n)||(tag!="PF1"&&tag!="PF2")||(r.b.n!=15&&r.b.n!=19))throw std::runtime_error("bad PF1/PF2 header");
    r.selfplay=tag=="PF2";
    if(r.selfplay&&(!(in>>r.game>>r.outcome)||r.outcome<-1||r.outcome>UNKNOWN_OUTCOME))throw std::runtime_error("bad PF2 result");
    if(!(in>>ply)||ply<0||ply>=r.b.n*r.b.n)throw std::runtime_error("bad PF1/PF2 ply");
    for(int i=0,m=0;i<ply;++i){if(!(in>>m)||!r.b.legal(m)||r.b.win(m,r.b.side()))throw std::runtime_error("bad PF1/PF2 history");r.b.play(m);}
    if(r.selfplay&&(!(in>>r.played)||!r.b.legal(r.played)))throw std::runtime_error("bad PF2 played move");
    if(!(in>>n)||n<1||n>r.b.n*r.b.n)throw std::runtime_error("bad PF1/PF2 candidate count");
    std::array<bool,MAX> seen{};
    for(int i=0,m=0,v=0;i<n;++i){if(!(in>>m>>v)||!r.b.legal(m)||seen[m]||v<-32768||v>32767||v==-30002)throw std::runtime_error("bad PF1/PF2 move or score");seen[m]=true;r.pv.push_back({m,v});}
    if(r.selfplay&&!seen[r.played])throw std::runtime_error("PF2 played move absent from candidates");
    std::string extra;if(in>>extra)throw std::runtime_error("extra PF1/PF2 fields");return r;
}
struct TrainStats {uint64_t count=0,pairs=0,teacher=0,self=0,outcomes=0;double sq=0,outcomeSq=0;};
void update(Model& m,const Row& r,float lr,float resultWeight,TrainStats& stats){
    const auto& b=r.b;int c=b.side();float scale=1/std::sqrt(float(std::max(b.ply,1)));float pred=0;
    for(int i=0;i<b.n*b.n;++i)if(b.a[i])pred+=(b.a[i]==c?1:-1)*m.stone(b,i)*scale;
    float target=std::tanh(r.pv.front().second/600.f),y=std::tanh(pred);
    if(r.selfplay&&r.outcome!=UNKNOWN_OUTCOME){target=(1-resultWeight)*target+resultWeight*r.outcome;stats.outcomeSq+=(r.outcome-y)*(r.outcome-y);++stats.outcomes;}
    float e=target-y;stats.sq+=e*e;float g=lr*e*(1-y*y)*scale;
    for(int i=0;i<b.n*b.n;++i)if(b.a[i])for(auto key:codes(b,i,b.a[i]))m.value[key]+=g*(b.a[i]==c?1:-1);
    auto best=r.pv.front();for(size_t k=1;k<r.pv.size();++k){auto alt=r.pv[k];if(best.second<=alt.second)continue;float gap=std::clamp((best.second-alt.second)/600.f,0.05f,2.f);float delta=m.rank(b,best.first,c)-m.rank(b,alt.first,c);
        float z=lr*0.25f*(gap-std::clamp(delta,-4.f,4.f));auto add=[&](int move,float p){auto f=codes(b,move,c);for(auto key:f)m.policy[key]+=p;for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)m.interaction[pairkey(f[i],f[j])]+=p;};add(best.first,z);add(alt.first,-z);++stats.pairs;}
    ++stats.count;if(r.selfplay)++stats.self;else ++stats.teacher;
}
std::vector<fs::path> datasetPaths(const fs::path& data,const std::string& ext=""){
    std::vector<fs::path> paths;auto fits=[&](const fs::path& p){return ext.empty()?(p.extension()==".pf1"||p.extension()==".pf2"):p.extension()==ext;};
    if(fs::is_directory(data)){for(const auto& e:fs::directory_iterator(data))if(e.is_regular_file()&&fits(e.path()))paths.push_back(e.path());}
    else if(fs::is_regular_file(data)&&fits(data))paths.push_back(data);
    std::sort(paths.begin(),paths.end());if(paths.empty())throw std::runtime_error("no data shards: "+data.string());return paths;
}
void reportTrain(int ep,const TrainStats& s,std::chrono::steady_clock::time_point start){
    if(!s.count)throw std::runtime_error("empty dataset");
    double secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<std::defaultfloat<<std::setprecision(6)<<"epoch "<<ep<<" rows "<<s.count<<" value_mse "<<s.sq/s.count<<" ranking_pairs "<<s.pairs<<" rows/s "<<s.count/std::max(secs,.001)<<" teacher_rows "<<s.teacher<<" selfplay_rows "<<s.self<<" terminal_target_rows "<<s.outcomes;
    if(s.outcomes)std::cout<<" outcome_mse "<<s.outcomeSq/s.outcomes;
    std::cout<<'\n';
}
void train(Model& m,const fs::path& data,const fs::path& output,int epochs,float lr){
    auto paths=datasetPaths(data);for(int ep=0;ep<epochs;++ep){TrainStats stats;auto start=std::chrono::steady_clock::now();for(const auto& p:paths){std::ifstream f(p);if(!f)throw std::runtime_error("cannot read dataset: "+p.string());std::string line;while(std::getline(f,line))update(m,parse(line),lr,.35f,stats);}reportTrain(ep+1,stats,start);m.save(output);}
}
// Streams shuffled shard order, not all rows in memory. A source is replayed
// only if the requested number of rows exceeds the rows available on disk.
struct DatasetStream {
    std::vector<fs::path> files;std::mt19937_64 rng;size_t cursor=0;std::ifstream file;bool expectedSelf=false;
    DatasetStream(std::vector<fs::path> p,uint64_t seed,bool self):files(std::move(p)),rng(seed),expectedSelf(self){std::shuffle(files.begin(),files.end(),rng);}
    Row next(){std::string line;size_t tries=0;while(true){if(file.is_open()&&std::getline(file,line)){if(line.empty())continue;auto r=parse(line);if(r.selfplay!=expectedSelf)throw std::runtime_error("wrong dataset source type");return r;}file.close();file.clear();if(++tries>files.size()+1)throw std::runtime_error("empty dataset source");if(cursor==files.size()){cursor=0;std::shuffle(files.begin(),files.end(),rng);}file.open(files[cursor++]);if(!file)throw std::runtime_error("cannot open training shard");}}
};
std::string cli_arg(int argc,char** argv,int& i){if(++i>=argc)throw std::runtime_error("missing argument value");return argv[i];}
uint64_t cli_num(const std::string& s){if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid nonnegative integer: "+s);size_t end=0;auto n=std::stoull(s,&end);if(end!=s.size())throw std::runtime_error("invalid integer");return n;}
int cli_int(const std::string& s,int lo,int hi){auto n=cli_num(s);if(n<uint64_t(lo)||n>uint64_t(hi))throw std::runtime_error("integer outside valid range: "+s);return int(n);}
float cli_float(const std::string& s,float lo,float hi){size_t n=0;float f=std::stof(s,&n);if(n!=s.size()||!std::isfinite(f)||f<lo||f>hi)throw std::runtime_error("number outside valid range: "+s);return f;}
int mixed_cli(int argc,char** argv){
    fs::path teacher,self,init,out;uint64_t rows=10000,seed=42;int epochs=2;float ratio=.7f,lr=.001f,weight=.35f;
    for(int i=2;i<argc;++i){std::string a=argv[i];if(a=="--help"){std::cout<<"train-mixed --teacher PF1_DIR --selfplay PF2_DIR --init MODEL --out MODEL [--teacher-ratio 0.7 --rows 10000 --epochs 2 --lr 0.001 --outcome-weight 0.35 --seed 42]\n";return 0;}auto v=cli_arg(argc,argv,i);if(a=="--teacher")teacher=v;else if(a=="--selfplay")self=v;else if(a=="--init")init=v;else if(a=="--out")out=v;else if(a=="--rows")rows=cli_num(v);else if(a=="--epochs")epochs=cli_int(v,1,10000);else if(a=="--teacher-ratio")ratio=cli_float(v,0,1);else if(a=="--lr")lr=cli_float(v,0.00000001f,1);else if(a=="--outcome-weight")weight=cli_float(v,0,1);else if(a=="--seed")seed=cli_num(v);else throw std::runtime_error("unknown argument: "+a);}
    if(out.empty()||init.empty()||!rows||rows>1000000000ULL)throw std::runtime_error("--init, --out and positive --rows required");
    if(fs::absolute(init).lexically_normal()==fs::absolute(out).lexically_normal()||fs::exists(out))throw std::runtime_error("refusing to overwrite initial/existing model; choose new --out");
    uint64_t tCount=uint64_t(std::llround(double(rows)*ratio)),sCount=rows-tCount;
    auto tPaths=tCount?datasetPaths(teacher,".pf1"):std::vector<fs::path>{};auto sPaths=sCount?datasetPaths(self,".pf2"):std::vector<fs::path>{};Model m;m.load(init);std::mt19937_64 rng(seed);
    if(!out.parent_path().empty())fs::create_directories(out.parent_path());
    for(int ep=1;ep<=epochs;++ep){std::optional<DatasetStream> ts,ss;if(tCount)ts.emplace(tPaths,rng(),false);if(sCount)ss.emplace(sPaths,rng(),true);auto start=std::chrono::steady_clock::now();auto t=tCount,s=sCount;TrainStats stats;
        while(t+s){bool takeT=t&&(!s||std::uniform_int_distribution<uint64_t>(0,t+s-1)(rng)<t);if(takeT){update(m,ts->next(),lr,weight,stats);--t;}else{update(m,ss->next(),lr,weight,stats);--s;}}
        reportTrain(ep,stats,start);fs::path temporary=out;temporary+=".partial";m.save(temporary);if(ep==epochs)fs::rename(temporary,out);
    }return 0;
}
