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
    std::string extra;if(in>>extra)throw std::runtime_error("extra PF1/PF2 fields");
    auto descending=[](auto a,auto b){return a.second>b.second;};
    if(!std::is_sorted(r.pv.begin(),r.pv.end(),descending))std::stable_sort(r.pv.begin(),r.pv.end(),descending);
    return r;
}
// PFB1 holds the same teacher labels as PF1. Explicit little-endian
// decoding keeps it portable, independent of native C++ struct padding.
struct DatasetReader {
    std::ifstream file;
    bool packed=false;
    void close(){file.close();file.clear();}
    bool isOpen()const{return file.is_open();}
    void open(const fs::path& p){
        close();packed=p.extension()==".pfb";
        file.open(p,std::ios::binary);
        if(!file)throw std::runtime_error("cannot open training shard: "+p.string());
        if(packed){char magic[4]{};file.read(magic,4);if(!file||std::string(magic,4)!="PFB1")throw std::runtime_error("bad PFB1 header");}
    }
    unsigned byte(){int v=file.get();if(v==EOF)throw std::runtime_error("truncated PFB1 record");return unsigned(v);}
    unsigned u16(){unsigned a=byte(),b=byte();return a|(b<<8);}
    bool next(Row& r){
        if(!packed){
            std::string line;
            while(std::getline(file,line)){if(!line.empty()){r=parse(line);return true;}}
            if(file.bad())throw std::runtime_error("dataset read error");
            return false;
        }
        int size=file.get();
        if(size==EOF){if(file.bad())throw std::runtime_error("PFB1 read error");return false;}
        r=Row{};r.b.n=size;
        unsigned ply=u16(),n=byte();
        if((size!=15&&size!=19)||ply>=unsigned(size*size)||!n||n>16)throw std::runtime_error("bad PFB1 row");
        for(unsigned i=0;i<ply;++i){int m=int(u16());if(!r.b.legal(m)||r.b.win(m,r.b.side()))throw std::runtime_error("bad PFB1 history");r.b.play(m);}
        std::array<bool,MAX> seen{};
        for(unsigned i=0;i<n;++i){int m=int(u16()),v=int(u16());if(v>=32768)v-=65536;
            if(!r.b.legal(m)||seen[m]||v==-30002)throw std::runtime_error("bad PFB1 candidate");
            seen[m]=true;r.pv.emplace_back(m,v);}
        auto descending=[](auto a,auto b){return a.second>b.second;};
        if(!std::is_sorted(r.pv.begin(),r.pv.end(),descending))std::stable_sort(r.pv.begin(),r.pv.end(),descending);
        return true;
    }
};
struct TrainOptions {
    float lr=.001f, policyLr=.0005f, resultWeight=.35f, policyOutcome=.05f;
    float teacherScale=600.f,selfScale=600.f,temperature=600.f;
    bool freezeBase=false;
};
struct TrainStats {
    uint64_t count=0,pairs=0,teacher=0,self=0,outcomes=0,policyRows=0,tieRows=0,policyOutcomeRows=0,policyGradientRows=0,distillRows=0;
    double sq=0,outcomeSq=0,valueCE=0,policyCE=0;
};
// Sparse accumulators merge repeated feature indices before updating, including
// opposite-color cancellation and hash collisions. Scratch memory is reused.
template<class T,size_t N> struct SparseAccumulator {
    std::array<T,N> data{};std::array<bool,N> seen{};std::vector<unsigned> touched;
    void add(unsigned k,T v){if(!seen[k]){seen[k]=true;touched.push_back(k);}data[k]+=v;}
    void reset(){for(unsigned k:touched){data[k]=0;seen[k]=false;}touched.clear();}
};
static double softmax(std::array<double,MAX>& p,size_t n){
    double max=*std::max_element(p.begin(),p.begin()+n),sum=0;
    if(!std::isfinite(max))throw std::runtime_error("nonfinite training logits");
    for(size_t i=0;i<n;++i){p[i]=std::exp(p[i]-max);sum+=p[i];}
    if(!(sum>0)||!std::isfinite(sum))throw std::runtime_error("nonfinite training probability");
    for(size_t i=0;i<n;++i)p[i]/=sum;
    return max+std::log(sum);
}
void learn(Model& m,const Row& r,const TrainOptions& opt,TrainStats& stats,bool modify=true){
    const auto& b=r.b;int c=b.side();double scale=1/std::sqrt(double(std::max(b.ply,1)));
    static thread_local SparseAccumulator<int,TABLE> value;
    static thread_local SparseAccumulator<double,TABLE> policy;
    static thread_local SparseAccumulator<double,PAIR> interaction;
    static thread_local SparseAccumulator<int,x2::COUNT> extraValue;
    static thread_local SparseAccumulator<double,x2::COUNT> extraPolicy;
    bool extended=m.extended();double pred=0,norm=0;
    for(int i=0;i<b.n*b.n;++i)if(b.a[i]){
        auto f=codes(b,i,b.a[i]);int sign=b.a[i]==c?1:-1;
        for(auto key:f)value.add(key,sign);
        if(extended)for(auto key:x2::keys(f))extraValue.add(key,sign);
    }
    for(auto k:value.touched){double f=value.data[k]*scale;pred+=f*m.value[k];if(!opt.freezeBase)norm+=f*f;}
    if(extended)for(auto k:extraValue.touched){double f=extraValue.data[k]*scale*x2::SCALE;pred+=f*m.extraValue[k];norm+=f*f;}
    if(!std::isfinite(pred))throw std::runtime_error("nonfinite value prediction");
    double raw=r.pv.front().second,unit=r.selfplay?opt.selfScale:opt.teacherScale;
    double target=std::tanh(raw/unit),y=std::tanh(pred),regret=0;size_t played=0;
    if(r.selfplay){
        for(size_t i=0;i<r.pv.size();++i)if(r.pv[i].first==r.played){played=i;break;}
        regret=std::max(0.,raw-r.pv[played].second);
    }
    if(r.selfplay&&r.outcome!=UNKNOWN_OUTCOME){
        // A result obtained after playing an inferior exploratory move is
        // weaker evidence about the optimal position value.
        double w=opt.resultWeight*std::exp(-regret/opt.selfScale);
        target=(1-w)*target+w*r.outcome;stats.outcomeSq+=(r.outcome-y)*(r.outcome-y);++stats.outcomes;
    }
    double e=target-y;stats.sq+=e*e;
    // BCE on p=(1+tanh(pred))/2. Its derivative is y-target, so an
    // incorrectly saturated value can still recover. Bound the aggregate
    // one-sample logit step even when many stones share the same features.
    stats.valueCE+=std::log1p(std::exp(-2*std::abs(pred)))+std::abs(pred)-target*pred;
    if(modify){
        double g=opt.lr*e*std::min(1.,4/std::max(norm,1.))*scale;
        if(!opt.freezeBase)for(auto k:value.touched)m.value[k]+=float(g*value.data[k]);
        if(extended)for(auto k:extraValue.touched)m.extraValue[k]+=float(g*x2::SCALE*extraValue.data[k]);
    }
    value.reset();if(extended)extraValue.reset();
    size_t n=r.pv.size();
    if(n>1){
        double spread=raw-r.pv.back().second;
        ++stats.policyRows;stats.pairs+=n-1;
        if(spread==0)++stats.tieRows;else ++stats.distillRows;
        bool eligible=r.selfplay&&std::abs(r.outcome)==1&&std::abs(raw)<9000&&regret<opt.temperature&&
           (played!=0||r.pv[1].second==raw)&&opt.policyOutcome>0;
        // Exact ties without an eligible outcome supply no gradient.
        // Skip their feature lookups entirely.
        if(spread>0||eligible){
            std::array<double,MAX> q,p,logits;
            std::array<Codes,MAX> features;
            std::array<x2::Keys,MAX> more;
            for(size_t i=0;i<n;++i){
                q[i]=(r.pv[i].second-raw)/opt.temperature;
                features[i]=codes(b,r.pv[i].first,c);auto f=features[i];double z=sum4(m.policy,f);
                for(int a=0;a<4;++a)for(int d=a+1;d<4;++d)z+=m.interaction[pairkey(f[a],f[d])];
                if(extended){more[i]=x2::keys(f);z+=x2::sum(m.extraPolicy,more[i]);}
                logits[i]=p[i]=z;
            }
            softmax(q,n);double logZ=softmax(p,n);
            // Small score spreads are weak evidence, not a reason
            // to erase existing move preferences. All-tied scores carry
            // no ranking evidence. Use a detached model prior for reward.
            double confidence=spread/(spread+opt.temperature),outcomeWeight=0;
            if(eligible&&(r.outcome==1||p[played]<1-1e-9)){
                outcomeWeight=opt.policyOutcome*(1-regret/opt.temperature);
                ++stats.policyOutcomeRows;
            }
            bool gradient=false;
            for(size_t i=0;i<n;++i){
                if(spread>0)stats.policyCE+=q[i]*(logZ-logits[i]);
                double reward=p[i];
                if(outcomeWeight>0)reward=r.outcome==1?(i==played?1.:0.):(i==played?0.:p[i]/(1-p[played]));
                double delta=(1-outcomeWeight)*confidence*(q[i]-p[i])+outcomeWeight*(reward-p[i]);
                gradient|=std::abs(delta)>1e-7;
                if(!modify||opt.policyLr==0||delta==0)continue;
                double g=delta*opt.policyLr/((opt.freezeBase?0.:10.)+(extended?x2::FEATURES*x2::SCALE*x2::SCALE:0.));auto f=features[i];
                if(!opt.freezeBase){for(auto key:f)policy.add(key,g);
                    for(int a=0;a<4;++a)for(int d=a+1;d<4;++d)interaction.add(pairkey(f[a],f[d]),g);}
                if(extended)for(auto key:more[i])extraPolicy.add(key,g*x2::SCALE);
            }
            if(modify){for(auto k:policy.touched)m.policy[k]+=float(policy.data[k]);for(auto k:interaction.touched)m.interaction[k]+=float(interaction.data[k]);policy.reset();interaction.reset();if(extended){for(auto k:extraPolicy.touched)m.extraPolicy[k]+=float(extraPolicy.data[k]);extraPolicy.reset();}}
            if(gradient)++stats.policyGradientRows;
        }
    }
    ++stats.count;if(r.selfplay)++stats.self;else ++stats.teacher;
}
// Legacy update retained for controlled ablation with the same replay,
// held-out groups and shuffled rows. This intentionally retains old MSE
// gradients and non-tied pair ranking rather than outcome policy credit.
void learnLegacy(Model& m,const Row& r,const TrainOptions& o,TrainStats& stats){
    if(m.extended())throw std::runtime_error("legacy optimizer only supports PFX1");
    const auto& b=r.b;int c=b.side();float scale=1/std::sqrt(float(std::max(b.ply,1)));float pred=0;
    for(int i=0;i<b.n*b.n;++i)if(b.a[i])pred+=(b.a[i]==c?1:-1)*m.stone(b,i)*scale;
    double target=std::tanh(r.pv.front().second/(r.selfplay?o.selfScale:o.teacherScale)),y=std::tanh(pred);
    if(r.selfplay&&r.outcome!=UNKNOWN_OUTCOME){target=(1-o.resultWeight)*target+o.resultWeight*r.outcome;stats.outcomeSq+=(r.outcome-y)*(r.outcome-y);++stats.outcomes;}
    double e=target-y;stats.sq+=e*e;stats.valueCE+=std::log1p(std::exp(-2*std::abs(double(pred))))+std::abs(double(pred))-target*pred;
    float g=float(o.lr*e*(1-y*y)*scale);
    for(int i=0;i<b.n*b.n;++i)if(b.a[i])for(auto key:codes(b,i,b.a[i]))m.value[key]+=g*(b.a[i]==c?1:-1);
    auto best=r.pv.front();if(r.pv.size()>1){++stats.policyRows;if(best.second==r.pv.back().second)++stats.tieRows;}
    for(size_t k=1;k<r.pv.size();++k){auto alt=r.pv[k];if(best.second<=alt.second)continue;
        float gap=std::clamp((best.second-alt.second)/600.f,.05f,2.f),delta=m.rank(b,best.first,c)-m.rank(b,alt.first,c);
        float z=o.policyLr*.5f*(gap-std::clamp(delta,-4.f,4.f));auto add=[&](int move,float p){auto f=codes(b,move,c);for(auto key:f)m.policy[key]+=p;for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)m.interaction[pairkey(f[i],f[j])]+=p;};
        add(best.first,z);add(alt.first,-z);++stats.pairs;
    }
    ++stats.count;if(r.selfplay)++stats.self;else ++stats.teacher;
}
std::vector<fs::path> datasetPaths(const fs::path& data,const std::string& ext=""){
    std::vector<fs::path> paths;auto fits=[&](const fs::path& p){return ext.empty()?(p.extension()==".pf1"||p.extension()==".pf2"||p.extension()==".pfb"):(p.extension()==ext||(ext==".pf1"&&p.extension()==".pfb"));};
    if(fs::is_directory(data)){for(const auto& e:fs::directory_iterator(data))if(e.is_regular_file()&&fits(e.path()))paths.push_back(e.path());}
    else if(fs::is_regular_file(data)&&fits(data))paths.push_back(data);
    std::sort(paths.begin(),paths.end());if(paths.empty())throw std::runtime_error("no data shards: "+data.string());return paths;
}
void reportTrain(int ep,const TrainStats& s,std::chrono::steady_clock::time_point start,uint64_t replay=0,const char* label="epoch"){
    if(!s.count)throw std::runtime_error("empty dataset");
    double secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<std::defaultfloat<<std::setprecision(6)<<label<<' '<<ep<<" rows "<<s.count<<" value_mse "<<s.sq/s.count
      <<" ranking_pairs "<<s.pairs<<" rows/s "<<s.count/std::max(secs,.001)<<" teacher_rows "<<s.teacher<<" selfplay_rows "<<s.self
      <<" terminal_target_rows "<<s.outcomes<<" value_ce "<<s.valueCE/s.count<<" policy_rows "<<s.policyRows
      <<" policy_logit_gradient_rows "<<s.policyGradientRows<<" tie_rows "<<s.tieRows<<" policy_outcome_rows "<<s.policyOutcomeRows<<" replay_rows "<<replay;
    std::cout<<" distill_rows "<<s.distillRows;
    if(s.distillRows)std::cout<<" policy_ce "<<s.policyCE/s.distillRows;
    if(s.outcomes)std::cout<<" outcome_mse "<<s.outcomeSq/s.outcomes;
    std::cout<<'\n';
}
void train(Model& m,const fs::path& data,const fs::path& output,int epochs,float lr){
    auto paths=datasetPaths(data);TrainOptions o;o.lr=lr;o.policyLr=lr*.5f;
    for(int ep=0;ep<epochs;++ep){TrainStats stats;auto start=std::chrono::steady_clock::now();
        for(const auto& p:paths){DatasetReader f;f.open(p);Row r;
            while(f.next(r))learn(m,r,o,stats);}
        reportTrain(ep+1,stats,start);m.save(output);
    }
}
// Bounded shuffle: game/shard order and rows within a moving buffer.
// Never exceed source length without draining a complete pass first.
struct DatasetStream {
    std::vector<fs::path> files;std::mt19937_64 rng;size_t cursor=0,capacity;
    DatasetReader file;bool expectedSelf=false;std::vector<Row> buffer;
    DatasetStream(std::vector<fs::path> p,uint64_t seed,bool self,size_t cap):files(std::move(p)),rng(seed),capacity(cap),expectedSelf(self){std::shuffle(files.begin(),files.end(),rng);buffer.reserve(capacity);}
    bool read(Row& r){
        while(true){
            if(file.isOpen()&&file.next(r)){if(r.selfplay!=expectedSelf)throw std::runtime_error("wrong dataset source type");return true;}
            file.close();if(cursor==files.size())return false;
            file.open(files[cursor++]);
        }
    }
    void fill(){
        if(cursor==files.size()&&!file.isOpen()){cursor=0;std::shuffle(files.begin(),files.end(),rng);}
        Row r;while(buffer.size()<capacity&&read(r))buffer.push_back(std::move(r));
        if(buffer.empty())throw std::runtime_error("empty dataset source");
    }
    Row next(){
        if(buffer.empty())fill();
        size_t i=std::uniform_int_distribution<size_t>(0,buffer.size()-1)(rng);
        Row r=std::move(buffer[i]),replacement;
        if(read(replacement))buffer[i]=std::move(replacement);else{if(i!=buffer.size()-1)buffer[i]=std::move(buffer.back());buffer.pop_back();}
        return r;
    }
};
std::string cli_arg(int argc,char** argv,int& i){if(++i>=argc)throw std::runtime_error("missing argument value");return argv[i];}
uint64_t cli_num(const std::string& s){if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid nonnegative integer: "+s);size_t end=0;auto n=std::stoull(s,&end);if(end!=s.size())throw std::runtime_error("invalid integer");return n;}
int cli_int(const std::string& s,int lo,int hi){auto n=cli_num(s);if(n<uint64_t(lo)||n>uint64_t(hi))throw std::runtime_error("integer outside valid range: "+s);return int(n);}
float cli_float(const std::string& s,float lo,float hi){size_t n=0;float f=std::stof(s,&n);if(n!=s.size()||!std::isfinite(f)||f<lo||f>hi)throw std::runtime_error("number outside valid range: "+s);return f;}
struct Split {std::vector<fs::path> training,validation;};
uint64_t splitHash(const fs::path& p){uint64_t h=14695981039346656037ULL;for(unsigned char c:p.filename().generic_string()){h^=c;h*=1099511628211ULL;}return Search::mix(h);}
Split splitDataset(const fs::path& data,const std::string& ext,float ratio){
    auto files=datasetPaths(data,ext);Split s;
    if(ratio<=0||files.size()<2){s.training=std::move(files);return s;}
    // Stable whole-shard split, independent of epoch and generation seed.
    // PF2 shards are whole games; PF1 shards contain consecutive teacher games.
    uint64_t threshold=uint64_t(std::llround(double(ratio)*10000));
    for(auto& p:files){if(splitHash(p)%10000<threshold)s.validation.push_back(p);else s.training.push_back(p);}
    if(s.training.empty())throw std::runtime_error("all shards held out; reduce --validation-ratio");
    return s;
}
void assess(Model& m,const std::vector<fs::path>& files,const TrainOptions& opt,int ep,uint64_t cap,const char* name){
    if(files.empty()||!cap)return;
    TrainStats stats;auto start=std::chrono::steady_clock::now();
    for(auto& p:files){DatasetReader f;f.open(p);Row r;
        while(stats.count<cap&&f.next(r))learn(m,r,opt,stats,false);
        if(stats.count>=cap)break;
    }
    if(stats.count)reportTrain(ep,stats,start,0,name);
}
int mixed_cli(int argc,char** argv){
    fs::path teacher,self,init,out;std::vector<fs::path> replay;
    uint64_t rows=10000,seed=42,validationRows=2000;int epochs=2,shuffle=512;
    float ratio=.7f,replayRatio=.35f,validationRatio=.05f;TrainOptions opt;bool policyExplicit=false,legacy=false,upgrade=false;
    for(int i=2;i<argc;++i){std::string a=argv[i];if(a=="--help"){std::cout<<"train-mixed --teacher PF1_DIR --selfplay PF2_DIR --init MODEL --out MODEL [--teacher-ratio .7 --rows 10000 --epochs 2 --optimizer stable|legacy --architecture keep|x2 --freeze-base 0 --lr .001 --policy-lr .0005 --outcome-weight .35 --policy-outcome-weight .05 --teacher-scale 600 --self-scale 600 --policy-temperature 600 --replay PF2_DIR (repeatable) --replay-ratio .35 --validation-ratio .05 --validation-rows 2000 --shuffle-buffer 512 --seed 42]\n";return 0;}
        auto v=cli_arg(argc,argv,i);
        if(a=="--teacher")teacher=v;else if(a=="--selfplay")self=v;else if(a=="--init")init=v;else if(a=="--out")out=v;
        else if(a=="--replay")replay.emplace_back(v);else if(a=="--rows")rows=cli_num(v);else if(a=="--epochs")epochs=cli_int(v,1,10000);
        else if(a=="--teacher-ratio")ratio=cli_float(v,0,1);else if(a=="--lr")opt.lr=cli_float(v,0,1);
        else if(a=="--optimizer"){if(v!="stable"&&v!="legacy")throw std::runtime_error("invalid optimizer");legacy=v=="legacy";}
        else if(a=="--architecture"){if(v!="keep"&&v!="x2")throw std::runtime_error("invalid architecture");upgrade=v=="x2";}
        else if(a=="--freeze-base")opt.freezeBase=cli_int(v,0,1)!=0;
        else if(a=="--policy-lr"){opt.policyLr=cli_float(v,0,1);policyExplicit=true;}
        else if(a=="--outcome-weight")opt.resultWeight=cli_float(v,0,1);else if(a=="--policy-outcome-weight")opt.policyOutcome=cli_float(v,0,1);
        else if(a=="--teacher-scale")opt.teacherScale=cli_float(v,1,32768);else if(a=="--self-scale")opt.selfScale=cli_float(v,1,32768);
        else if(a=="--policy-temperature")opt.temperature=cli_float(v,1,32768);else if(a=="--seed")seed=cli_num(v);
        else if(a=="--replay-ratio")replayRatio=cli_float(v,0,1);else if(a=="--validation-ratio")validationRatio=cli_float(v,0,.5f);
        else if(a=="--validation-rows")validationRows=cli_num(v);else if(a=="--shuffle-buffer")shuffle=cli_int(v,1,65536);
        else throw std::runtime_error("unknown argument: "+a);
    }
    if(!policyExplicit)opt.policyLr=opt.lr*.5f;
    if(out.empty()||init.empty()||!rows||rows>1000000000ULL||validationRows>1000000)throw std::runtime_error("invalid mixed training settings");
    if(fs::absolute(init).lexically_normal()==fs::absolute(out).lexically_normal()||fs::exists(out))throw std::runtime_error("refusing to overwrite initial/existing model; choose new --out");
    uint64_t tCount=uint64_t(std::llround(double(rows)*ratio)),sCount=rows-tCount;
    uint64_t rCount=replay.empty()?0:uint64_t(std::llround(double(sCount)*replayRatio));sCount-=rCount;
    Split t,s,r;
    if(tCount)t=splitDataset(teacher,".pf1",validationRatio);
    if(sCount)s=splitDataset(self,".pf2",validationRatio);
    // Keep source groups disjoint: do not replay a source listed twice or
    // accidentally train on a held-out game in the current source.
    std::vector<fs::path> used;
    if(sCount)used.push_back(fs::weakly_canonical(self));
    if(rCount)for(auto& path:replay){
        auto canonical=fs::weakly_canonical(path);
        if(std::find(used.begin(),used.end(),canonical)!=used.end())throw std::runtime_error("duplicate replay source");
        used.push_back(canonical);auto z=splitDataset(path,".pf2",validationRatio);
        r.training.insert(r.training.end(),z.training.begin(),z.training.end());
        r.validation.insert(r.validation.end(),z.validation.begin(),z.validation.end());
    }
    std::vector<fs::path> all=s.training;all.insert(all.end(),s.validation.begin(),s.validation.end());
    all.insert(all.end(),r.training.begin(),r.training.end());all.insert(all.end(),r.validation.begin(),r.validation.end());
    for(auto& p:all)p=fs::weakly_canonical(p);
    std::sort(all.begin(),all.end());if(std::adjacent_find(all.begin(),all.end())!=all.end())throw std::runtime_error("overlapping selfplay/replay files");
    Model m;m.load(init);if(upgrade)m.upgrade();
    if(legacy&&(m.extended()||opt.freezeBase))throw std::runtime_error("legacy optimizer requires unfrozen PFX1");
    if(opt.freezeBase&&!m.extended())throw std::runtime_error("--freeze-base requires PFX2 / --architecture x2");
    std::mt19937_64 rng(seed);
    if(!out.parent_path().empty())fs::create_directories(out.parent_path());
    std::cout<<"Training "<<(m.extended()?"DPL-X2":"DPL-X")<<' '<<(legacy?"legacy":"stable")<<" | value_lr "<<opt.lr<<" policy_lr "<<opt.policyLr<<" target_rows "<<tCount<<'/'<<sCount<<'/'<<rCount
      <<" | frozen_base "<<opt.freezeBase<<" | heldout shards "<<t.validation.size()<<'/'<<s.validation.size()<<'/'<<r.validation.size()<<'\n';
    auto validate=[&](int ep){assess(m,t.validation,opt,ep,validationRows,"validation_teacher");assess(m,s.validation,opt,ep,validationRows,"validation_selfplay");assess(m,r.validation,opt,ep,validationRows,"validation_replay");};
    validate(0);
    for(int ep=1;ep<=epochs;++ep){
        std::optional<DatasetStream> ts,ss,rs;
        if(tCount)ts.emplace(t.training,rng(),false,shuffle);
        if(sCount)ss.emplace(s.training,rng(),true,shuffle);
        if(rCount)rs.emplace(r.training,rng(),true,shuffle);
        auto start=std::chrono::steady_clock::now();auto tc=tCount,sc=sCount,rc=rCount;TrainStats stats;
        auto step=[&](const Row& row){if(legacy)learnLegacy(m,row,opt,stats);else learn(m,row,opt,stats);};
        while(tc+sc+rc){auto n=std::uniform_int_distribution<uint64_t>(0,tc+sc+rc-1)(rng);
            if(n<tc){step(ts->next());--tc;}
            else if(n<tc+sc){step(ss->next());--sc;}
            else{step(rs->next());--rc;}
        }
        reportTrain(ep,stats,start,rCount);validate(ep);
        fs::path temporary=out;temporary+=".partial";m.save(temporary);if(ep==epochs)fs::rename(temporary,out);
    }return 0;
}
