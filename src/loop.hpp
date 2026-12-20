#pragma once

namespace curriculum {
struct Config{
    fs::path initial,teacher,out;
    int generations=100,stopAfter=0,games=10000,arenaGames=400,workers=6,epochs=2,size=15,depth=6,width=24;
    uint64_t nodes=512,arenaNodes=2048,rows=100000,seed=42;
    float startTeacher=.85f,endTeacher=0,lr=.001f,weight=.35f,threshold=.55f;
};
std::string number(float f){std::ostringstream o;o<<std::setprecision(9)<<f;return o.str();}
float ratio(const Config& c,int gen){
    if(c.generations==1)return c.startTeacher;
    return float(c.startTeacher+(double(c.endTeacher)-c.startTeacher)*(gen-1)/(c.generations-1));
}
std::string teacherSignature(const Config& c){
    if(c.startTeacher==0&&c.endTeacher==0)return "none";
    std::ostringstream o;for(const auto& p:datasetPaths(c.teacher,".pf1"))o<<sp::fingerprint(p)<<' ';
    return o.str();
}
std::string manifest(const Config& c){
    std::ostringstream o;o<<"PFLOOP3\ninitial "<<sp::fingerprint(c.initial)<<"\nteacher "<<teacherSignature(c)
      <<"\ngenerations "<<c.generations<<"\ngames "<<c.games<<"\narena_games "<<c.arenaGames
      <<"\nsize "<<c.size<<"\ndepth "<<c.depth<<"\nwidth "<<c.width<<"\nnodes "<<c.nodes<<"\narena_nodes "<<c.arenaNodes
      <<"\nrows "<<c.rows<<"\nepochs "<<c.epochs<<"\nseed "<<c.seed<<"\nstart_teacher "<<number(c.startTeacher)
      <<"\nend_teacher "<<number(c.endTeacher)<<"\nlr "<<number(c.lr)<<"\noutcome_weight "<<number(c.weight)
      <<"\nthreshold "<<number(c.threshold)<<'\n';return o.str();
}
int invoke(int (*fn)(int,char**),std::vector<std::string> args){
    std::vector<char*> argv;for(auto& a:args)argv.push_back(a.data());return fn(int(argv.size()),argv.data());
}
fs::path genPath(const Config& c,int gen){std::ostringstream o;o<<"gen"<<std::setw(3)<<std::setfill('0')<<gen;return c.out/o.str();}
std::string checkpoint(const fs::path& prior,const fs::path& candidate,const fs::path& champion,const fs::path& arena,bool promoted){
    std::ostringstream s;s<<"PFGEN1 "<<sp::fingerprint(prior)<<' '<<sp::fingerprint(candidate)<<' '
     <<sp::fingerprint(champion)<<' '<<sp::fingerprint(arena/"summary.txt")<<' '<<int(promoted)<<'\n';return s.str();
}
void run(Config c){
    if(c.initial.empty()||c.out.empty()||c.startTeacher<c.endTeacher||c.nodes<=uint64_t(c.width)||
       c.arenaNodes<=uint64_t(c.width)||c.arenaGames%2||(c.size!=15&&c.size!=19)||!c.rows||c.rows>1000000000||
       c.stopAfter>c.generations)throw std::runtime_error("invalid loop settings (require initial model, out, even arena games, valid nodes and decreasing teacher ratio)");
    Model m;m.load(c.initial);league::bindManifest(c.out,manifest(c));
    auto initial=c.out/"initial.pfx";if(!fs::exists(initial))league::copyModel(c.initial,initial);
    if(sp::fingerprint(initial)!=sp::fingerprint(c.initial))throw std::runtime_error("initial checkpoint differs");
    fs::path champion=initial;int limit=c.stopAfter?c.stopAfter:c.generations;
    for(int gen=1;gen<=limit;++gen){
        auto dir=genPath(c,gen),data=dir/"selfplay",candidate=dir/"candidate.pfx",next=dir/"champion.pfx",arena=dir/"arena",done=dir/"complete.txt";
        fs::create_directories(dir);
        if(fs::exists(done)){
            auto s=league::readText(done);
            bool promoted=s==checkpoint(champion,candidate,next,arena,true);
            if(!promoted&&s!=checkpoint(champion,candidate,next,arena,false))throw std::runtime_error("generation checkpoint differs");
            if(sp::fingerprint(next)!=sp::fingerprint(promoted?candidate:champion))throw std::runtime_error("generation champion mismatch");
            std::cout<<"Gen "<<gen<<" already complete, promoted "<<(promoted?"true":"false")<<'\n';
            champion=next;continue;
        }
        float teacherRatio=ratio(c,gen);auto seed=sp::seedGame(c.seed,gen);
        std::cout<<"Generation "<<gen<<'/'<<c.generations<<" | teacher "<<number(teacherRatio)<<" | selfplay "<<number(1-teacherRatio)<<'\n'<<std::flush;
        auto st=[](auto x){return std::to_string(x);};
        if(!fs::exists(candidate)){
            if(invoke(selfplay_cli,{"pentaflux","selfplay","--model",champion.string(),"--out",data.string(),
                "--games",st(c.games),"--workers",st(c.workers),"--nodes",st(c.nodes),"--root-width",st(c.width),
                "--depth",st(c.depth),"--size",st(c.size),"--seed",st(seed)})!=0)throw std::runtime_error("selfplay failed");
            if(invoke(mixed_cli,{"pentaflux","train-mixed","--teacher",c.teacher.string(),"--selfplay",data.string(),
                "--init",champion.string(),"--out",candidate.string(),"--teacher-ratio",number(teacherRatio),
                "--rows",st(c.rows),"--epochs",st(c.epochs),"--lr",number(c.lr),"--outcome-weight",number(c.weight),
                "--seed",st(sp::seedGame(seed,1))})!=0)throw std::runtime_error("training failed");
        }else{Model verify;verify.load(candidate);std::cout<<"Reusing completed candidate\n";}
        league::Config a;a.champion=champion;a.candidate=candidate;a.out=arena;a.games=c.arenaGames;
        a.workers=c.workers;a.nodes=c.arenaNodes;a.width=c.width;a.depth=c.depth;a.size=c.size;a.threshold=c.threshold;
        a.seed=sp::seedGame(seed,2);
        auto result=league::arena(a);bool promoted=league::passed(a,result);auto source=promoted?candidate:champion;
        if(!fs::exists(next))league::copyModel(source,next);
        else if(sp::fingerprint(next)!=sp::fingerprint(source))throw std::runtime_error("existing generation champion differs");
        league::publish(done,checkpoint(champion,candidate,next,arena,promoted));
        champion=next;std::cout<<"Generation "<<gen<<" complete | promoted "<<(promoted?"true":"false")<<" | champion "<<champion.string()<<'\n'<<std::flush;
    }
    if(limit==c.generations){
        auto final=c.out/"champion.pfx";if(!fs::exists(final))league::copyModel(champion,final);
        else if(sp::fingerprint(final)!=sp::fingerprint(champion))throw std::runtime_error("final champion mismatch");
        champion=final;
    }
    std::cout<<"Loop checkpoint: "<<champion.string()<<'\n';
}
int cli(int argc,char** argv){
    Config c;for(int i=2;i<argc;++i){
        std::string a=argv[i];if(a=="--help"){std::cout<<"loop --init FILE --teacher PF1_DIR --out DIR [--generations 100 --stop-after N --games 10000 --workers 6 --nodes 512 --arena-games 400 --arena-nodes 2048 --root-width 24 --depth 6 --size 15 --rows 100000 --epochs 2 --start-teacher .85 --end-teacher 0 --lr .001 --outcome-weight .35 --threshold .55 --seed 42]\n";return 0;}
        auto v=cli_arg(argc,argv,i);
        if(a=="--init")c.initial=v;else if(a=="--teacher")c.teacher=v;else if(a=="--out")c.out=v;
        else if(a=="--generations")c.generations=cli_int(v,1,10000);else if(a=="--stop-after")c.stopAfter=cli_int(v,1,10000);
        else if(a=="--games")c.games=cli_int(v,1,1000000);else if(a=="--arena-games")c.arenaGames=cli_int(v,2,1000000);
        else if(a=="--workers")c.workers=cli_int(v,1,256);else if(a=="--epochs")c.epochs=cli_int(v,1,10000);
        else if(a=="--nodes")c.nodes=cli_num(v);else if(a=="--arena-nodes")c.arenaNodes=cli_num(v);
        else if(a=="--root-width")c.width=cli_int(v,1,MAX);else if(a=="--depth")c.depth=cli_int(v,1,30);
        else if(a=="--size")c.size=cli_int(v,15,19);else if(a=="--rows")c.rows=cli_num(v);else if(a=="--seed")c.seed=cli_num(v);
        else if(a=="--start-teacher")c.startTeacher=cli_float(v,0,1);else if(a=="--end-teacher")c.endTeacher=cli_float(v,0,1);
        else if(a=="--lr")c.lr=cli_float(v,.00000001f,1);else if(a=="--outcome-weight")c.weight=cli_float(v,0,1);
        else if(a=="--threshold")c.threshold=cli_float(v,.5,1);else throw std::runtime_error("unknown loop option "+a);
    }run(c);return 0;
}
} // namespace curriculum
