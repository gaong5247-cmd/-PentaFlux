#pragma once

namespace curriculum {
struct Config{
    fs::path initial,teacher,out;
    int generations=100,stopAfter=0,games=10000,arenaGames=400,workers=6,epochs=2,size=15,depth=6,width=24;
    uint64_t nodes=512,arenaNodes=2048,rows=100000,seed=42;
    uint64_t rowsStep=0,maxRows=1000000000ULL,selfPositions=0,selfStep=0,maxSelfPositions=1000000000ULL;
    int selfMaxGames=1000000;float reanalyzeRatio=0;
    bool dual=false;progression::Policy promotion;
    float startTeacher=.85f,endTeacher=0,lr=.001f,weight=.35f,threshold=.55f;
    float policyLr=-1,policyOutcome=.05f,teacherScale=600,selfScale=600,temperature=600,replayRatio=.35f,validationRatio=.05f;
    int replayGens=4,shuffle=512;uint64_t validationRows=2000;
    bool adaptive=true,acceptedSchedule=true,upgrade=false,freezeBase=false;std::string optimizer="stable";
    uint64_t reanalyzeNodes=0;int reanalyzeStride=4,reanalyzeMinDepth=2;std::vector<fs::path> externalReplay;
};
std::string number(float f){std::ostringstream o;o<<std::setprecision(9)<<f;return o.str();}
float ratio(const Config& c,int gen){
    if(c.generations==1)return c.startTeacher;
    return float(c.startTeacher+(double(c.endTeacher)-c.startTeacher)*(gen-1)/(c.generations-1));
}
std::string teacherSignature(const Config& c){
    if(c.startTeacher==0&&c.endTeacher==0)return "none";
    std::ostringstream o;for(const auto& p:datasetPaths(c.teacher,".pf1"))o<<splitHash(p)<<':'<<sp::fingerprint(p)<<' ';
    return o.str();
}
std::string replaySignature(const Config& c){
    std::ostringstream o;for(auto& dir:c.externalReplay){uint64_t h=0;for(auto& p:datasetPaths(dir,".pf2"))h=Search::mix(h^sp::fingerprint(p)^splitHash(p));o<<h<<' ';}
    return o.str();
}
bool growth(const Config& c){return c.rowsStep||c.maxRows!=1000000000ULL||c.selfPositions||c.reanalyzeRatio;}
uint64_t scaled(uint64_t base,uint64_t step,uint64_t cap,int generation){
    uint64_t n=uint64_t(generation-1);if(n&&step>(cap-base)/n)return cap;return base+n*step;
}
std::string manifest(const Config& c){
    std::ostringstream o;o<<(c.dual?"PFLOOP7\n":growth(c)?"PFLOOP6\n":"PFLOOP5\n")<<"search_revision 2\ninitial "<<sp::fingerprint(c.initial)<<"\nteacher "<<teacherSignature(c)
      <<"\ngenerations "<<c.generations<<"\ngames "<<c.games<<"\narena_games "<<c.arenaGames
      <<"\nsize "<<c.size<<"\ndepth "<<c.depth<<"\nwidth "<<c.width<<"\nnodes "<<c.nodes<<"\narena_nodes "<<c.arenaNodes
      <<"\nrows "<<c.rows<<"\nepochs "<<c.epochs<<"\nseed "<<c.seed<<"\nstart_teacher "<<number(c.startTeacher)
      <<"\nend_teacher "<<number(c.endTeacher)<<"\nlr "<<number(c.lr)<<"\noutcome_weight "<<number(c.weight)
      <<"\noptimizer "<<c.optimizer<<"\npolicy_lr "<<number(c.policyLr)<<"\npolicy_outcome "<<number(c.policyOutcome)
      <<"\nteacher_scale "<<number(c.teacherScale)<<"\nself_scale "<<number(c.selfScale)<<"\npolicy_temperature "<<number(c.temperature)
      <<"\nreplay_generations "<<c.replayGens<<"\nreplay_ratio "<<number(c.replayRatio)<<"\nexternal_replay "<<replaySignature(c)
      <<"\nvalidation_ratio "<<number(c.validationRatio)<<"\nvalidation_rows "<<c.validationRows<<"\nshuffle "<<c.shuffle
      <<"\nadaptive "<<c.adaptive<<"\naccepted_schedule "<<c.acceptedSchedule
      <<"\narchitecture "<<(c.upgrade?"x2":"keep")<<"\nfreeze_base "<<c.freezeBase
      <<"\nreanalyze_nodes "<<c.reanalyzeNodes<<"\nreanalyze_stride "<<c.reanalyzeStride<<"\nreanalyze_min_depth "<<c.reanalyzeMinDepth
      <<"\nthreshold "<<number(c.threshold)<<'\n';
    if(growth(c))o<<"rows_step "<<c.rowsStep<<"\nmax_rows "<<c.maxRows<<"\nselfplay_positions "<<c.selfPositions
      <<"\nselfplay_positions_step "<<c.selfStep<<"\nmax_selfplay_positions "<<c.maxSelfPositions
      <<"\nselfplay_max_games "<<c.selfMaxGames<<"\nreanalyze_ratio "<<number(c.reanalyzeRatio)<<'\n';
    if(c.dual)o<<"promotion dual\nlatest_threshold "<<number(c.promotion.latest)<<"\nreject_threshold "<<number(c.promotion.reject)
      <<"\nretry_games "<<c.promotion.retryGames<<"\nchampion_every "<<c.promotion.championEvery<<'\n';
    return o.str();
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
       c.stopAfter>c.generations||c.validationRows>1000000)throw std::runtime_error("invalid loop settings (require initial model, out, even arena games, valid nodes and decreasing teacher ratio)");
    if(!c.maxRows||c.maxRows>1000000000ULL||c.rows>c.maxRows||c.rowsStep>1000000000ULL||
       !c.maxSelfPositions||c.maxSelfPositions>1000000000ULL||c.selfPositions>c.maxSelfPositions||c.selfStep>1000000000ULL||
       (!c.selfPositions&&(c.selfStep||c.maxSelfPositions!=1000000000ULL||c.selfMaxGames!=1000000))||
       (c.reanalyzeRatio&&!c.reanalyzeNodes))throw std::runtime_error("invalid growth settings (position step/cap requires position mode; ratio requires reanalysis)");
    if(c.selfPositions&&scaled(c.selfPositions,c.selfStep,c.maxSelfPositions,c.generations)>uint64_t(c.selfMaxGames)*uint64_t(c.size*c.size-2))
        throw std::runtime_error("scheduled selfplay target exceeds maximum possible game rows");
    if(c.dual&&(c.promotion.reject>c.promotion.latest||c.promotion.latest>c.threshold||c.promotion.retryGames%2))
        throw std::runtime_error("dual promotion requires reject <= latest <= official threshold and even retry games");
    Model m;m.load(c.initial);
    if(c.optimizer=="legacy"&&(m.extended()||c.upgrade||c.freezeBase))throw std::runtime_error("legacy optimizer requires unfrozen PFX1");
    if(c.freezeBase&&!m.extended()&&!c.upgrade)throw std::runtime_error("--freeze-base requires PFX2 or --architecture x2");
    if(c.reanalyzeNodes&&(c.reanalyzeNodes<=c.nodes||c.reanalyzeMinDepth>std::max(c.depth,10)))throw std::runtime_error("reanalysis nodes must exceed selfplay nodes; invalid minimum depth");
    league::bindManifest(c.out,manifest(c));
    auto initial=c.out/"initial.pfx";if(!fs::exists(initial))league::copyModel(c.initial,initial);
    if(sp::fingerprint(initial)!=sp::fingerprint(c.initial))throw std::runtime_error("initial checkpoint differs");
    fs::path champion=initial,latest=initial;int limit=c.stopAfter?c.stopAfter:c.generations;int accepted=0,streak=0;
    for(int gen=1;gen<=limit;++gen){
        auto dir=genPath(c,gen),data=dir/"selfplay",candidate=dir/"candidate.pfx",next=dir/"champion.pfx",arena=dir/"arena",done=dir/"complete.txt";
        auto nextLatest=dir/"latest.pfx";
        fs::create_directories(dir);
        auto seed=sp::seedGame(c.seed,gen);
        auto arenaConfig=[&]{league::Config a;a.champion=c.dual?latest:champion;a.candidate=candidate;a.out=arena;a.games=c.arenaGames;
            a.workers=c.workers;a.nodes=c.arenaNodes;a.width=c.width;a.depth=c.depth;a.size=c.size;a.threshold=c.threshold;a.seed=sp::seedGame(seed,2);return a;};
        bool periodic=gen%c.promotion.championEvery==0||gen==c.generations;
        auto dualFinish=[&](bool completed){
            auto d=progression::decide(arenaConfig(),champion,c.promotion,c.threshold,periodic,completed);
            progression::verifyOrCopy(d.latest,nextLatest,completed);progression::verifyOrCopy(d.official,next,completed);
            auto state=progression::checkpoint(latest,champion,candidate,nextLatest,next,d);
            if(completed){if(league::readText(done)!=state)throw std::runtime_error("dual generation checkpoint differs");}
            else league::publish(done,state);
            latest=nextLatest;champion=next;
            if(d.advanced()){++accepted;streak=0;}else ++streak;
            if(!completed&&!fs::exists(genPath(c,gen+1)/"complete.txt")){progression::alias(latest,c.out/"latest.pfx");progression::alias(champion,c.out/"champion.pfx");}
            std::cout<<(completed?"Gen ":"Generation ")<<gen<<(completed?" already complete":" complete")
                <<" | latest_accepted "<<(d.advanced()?"true":"false")<<" | promoted "<<(d.promoted?"true":"false")
                <<" | rollback "<<(d.rollback?"true":"false")<<" | latest "<<latest.string()<<" | champion "<<champion.string()<<'\n'<<std::flush;
        };
        if(fs::exists(done)){
            if(c.dual){dualFinish(true);continue;}
            auto s=league::readText(done);
            bool promoted=s==checkpoint(champion,candidate,next,arena,true);
            if(!promoted&&s!=checkpoint(champion,candidate,next,arena,false))throw std::runtime_error("generation checkpoint differs");
            if(sp::fingerprint(next)!=sp::fingerprint(promoted?candidate:champion))throw std::runtime_error("generation champion mismatch");
            std::cout<<"Gen "<<gen<<" already complete, promoted "<<(promoted?"true":"false")<<'\n';
            champion=next;if(promoted){++accepted;streak=0;}else ++streak;continue;
        }
        float teacherRatio=ratio(c,c.acceptedSchedule?accepted+1:gen);
        const auto& trainingModel=c.dual?latest:champion;
        float decay=c.adaptive?std::ldexp(1.f,-std::min(streak,3)):1.f;
        float lr=c.lr==0?0:std::max(.00000001f,c.lr*decay),policyLr=(c.policyLr<0?c.lr*.5f:c.policyLr)*decay;
        std::cout<<"Generation "<<gen<<'/'<<c.generations<<" | teacher "<<number(teacherRatio)<<" | selfplay "<<number(1-teacherRatio)<<" | accepted "<<accepted<<" | reject_streak "<<streak<<" | value_lr "<<number(lr)<<" | policy_lr "<<number(policyLr)<<'\n'<<std::flush;
        auto generationRows=scaled(c.rows,c.rowsStep,c.maxRows,gen);
        auto generationPositions=scaled(c.selfPositions,c.selfStep,c.maxSelfPositions,gen);
        std::cout<<"Data budget | train rows "<<generationRows<<" | ";
        if(generationPositions)std::cout<<"selfplay positions "<<generationPositions;else std::cout<<"selfplay games "<<c.games;
        if(c.reanalyzeRatio)std::cout<<" | reanalysis ratio "<<number(c.reanalyzeRatio);
        std::cout<<'\n'<<std::flush;
        auto st=[](auto x){return std::to_string(x);};
        if(!fs::exists(candidate)){
            std::vector<std::string> selfArgs={"pentaflux","selfplay","--model",trainingModel.string(),"--out",data.string(),
                "--workers",st(c.workers),"--nodes",st(c.nodes),"--root-width",st(c.width),
                "--depth",st(c.depth),"--size",st(c.size),"--seed",st(seed)};
            if(generationPositions)selfArgs.insert(selfArgs.end(),{"--positions",st(generationPositions),"--max-games",st(c.selfMaxGames)});
            else selfArgs.insert(selfArgs.end(),{"--games",st(c.games)});
            if(invoke(selfplay_cli,std::move(selfArgs))!=0)throw std::runtime_error("selfplay failed");
            if(c.reanalyzeNodes){
                auto refined=dir/"reanalyzed";
                std::vector<std::string> reArgs={"pentaflux","reanalyze","--model",trainingModel.string(),"--input",data.string(),"--out",refined.string(),
                    "--nodes",st(c.reanalyzeNodes),"--depth",st(std::max(c.depth,10)),"--min-depth",st(c.reanalyzeMinDepth),"--root-width",st(c.width),
                    "--workers",st(c.workers),"--seed",st(seed)};
                if(c.reanalyzeRatio)reArgs.insert(reArgs.end(),{"--ratio",number(c.reanalyzeRatio)});
                else reArgs.insert(reArgs.end(),{"--stride",st(c.reanalyzeStride)});
                if(invoke(reanalysis::cli,std::move(reArgs))!=0)throw std::runtime_error("reanalysis failed");
                data=refined; // never duplicate raw and refined versions of a position
            }
            std::vector<std::string> args={"pentaflux","train-mixed","--teacher",c.teacher.string(),"--selfplay",data.string(),
                "--init",trainingModel.string(),"--out",candidate.string(),"--teacher-ratio",number(teacherRatio),
                "--rows",st(generationRows),"--epochs",st(c.epochs),"--optimizer",c.optimizer,"--architecture",c.upgrade?"x2":"keep","--freeze-base",st(int(c.freezeBase)),"--lr",number(lr),"--policy-lr",number(policyLr),"--outcome-weight",number(c.weight),
                "--policy-outcome-weight",number(c.policyOutcome),"--teacher-scale",number(c.teacherScale),"--self-scale",number(c.selfScale),
                "--policy-temperature",number(c.temperature),"--validation-ratio",number(c.validationRatio),"--validation-rows",st(c.validationRows),
                "--shuffle-buffer",st(c.shuffle),"--replay-ratio",number(c.replayRatio),"--seed",st(sp::seedGame(seed,1))};
            if(c.replayRatio>0){
                for(int prev=std::max(1,gen-c.replayGens);prev<gen;++prev){args.push_back("--replay");args.push_back((genPath(c,prev)/(c.reanalyzeNodes?"reanalyzed":"selfplay")).string());}
                for(auto& path:c.externalReplay){args.push_back("--replay");args.push_back(path.string());}
            }
            if(invoke(mixed_cli,std::move(args))!=0)throw std::runtime_error("training failed");
        }else{Model verify;verify.load(candidate);std::cout<<"Reusing completed candidate\n";}
        if(c.dual){dualFinish(false);continue;}
        auto a=arenaConfig();
        auto result=league::arena(a);bool promoted=league::passed(a,result);auto source=promoted?candidate:champion;
        if(!fs::exists(next))league::copyModel(source,next);
        else if(sp::fingerprint(next)!=sp::fingerprint(source))throw std::runtime_error("existing generation champion differs");
        league::publish(done,checkpoint(champion,candidate,next,arena,promoted));
        champion=next;if(promoted){++accepted;streak=0;}else ++streak;std::cout<<"Generation "<<gen<<" complete | promoted "<<(promoted?"true":"false")<<" | champion "<<champion.string()<<'\n'<<std::flush;
    }
    if(c.dual){
        // Repair convenience aliases after interruption, without moving them
        // backwards if a user resumes with an earlier stop-after boundary.
        if(limit==c.generations||!fs::exists(genPath(c,limit+1)/"complete.txt")){
            progression::alias(latest,c.out/"latest.pfx");progression::alias(champion,c.out/"champion.pfx");
        }
        std::cout<<"Loop checkpoint: latest "<<latest.string()<<" | champion "<<champion.string()<<'\n';return;
    }
    if(limit==c.generations){
        auto final=c.out/"champion.pfx";if(!fs::exists(final))league::copyModel(champion,final);
        else if(sp::fingerprint(final)!=sp::fingerprint(champion))throw std::runtime_error("final champion mismatch");
        champion=final;
    }
    std::cout<<"Loop checkpoint: "<<champion.string()<<'\n';
}
int cli(int argc,char** argv){
    Config c;bool explicitGames=false,explicitStride=false,explicitDualOption=false;for(int i=2;i<argc;++i){
        std::string a=argv[i];if(a=="--help"){std::cout<<"loop --init FILE --teacher PF1_DIR --out DIR [--generations 100 --stop-after N --games 10000 | --selfplay-positions N --selfplay-positions-step N --max-selfplay-positions N --selfplay-max-games 1000000] [--workers 6 --nodes 512 --arena-games 400 --arena-nodes 2048 --root-width 24 --depth 6 --size 15 --rows 100000 --rows-step N --max-rows N --epochs 2 --start-teacher .85 --end-teacher 0 --optimizer stable|legacy --architecture keep|x2 --freeze-base 0 --reanalyze-nodes 0 --reanalyze-stride 4 | --reanalyze-ratio .5 --reanalyze-min-depth 2 --lr .001 --outcome-weight .35 --policy-lr .0005 --policy-outcome-weight .05 --teacher-scale 600 --self-scale 600 --policy-temperature 600 --replay-gens 4 --replay-ratio .35 --replay PF2_DIR --validation-ratio .05 --validation-rows 2000 --shuffle-buffer 512 --schedule accepted|generations --adaptive-lr 1 --promotion strict|dual --latest-threshold .50 --reject-threshold .47 --retry-games 400 --champion-every 5 --threshold .55 --seed 42]\n";return 0;}
        auto v=cli_arg(argc,argv,i);
        if(a=="--init")c.initial=v;else if(a=="--teacher")c.teacher=v;else if(a=="--out")c.out=v;
        else if(a=="--generations")c.generations=cli_int(v,1,10000);else if(a=="--stop-after")c.stopAfter=cli_int(v,1,10000);
        else if(a=="--games"){c.games=cli_int(v,1,1000000);explicitGames=true;}else if(a=="--arena-games")c.arenaGames=cli_int(v,2,1000000);
        else if(a=="--workers")c.workers=cli_int(v,1,256);else if(a=="--epochs")c.epochs=cli_int(v,1,10000);
        else if(a=="--nodes")c.nodes=cli_num(v);else if(a=="--arena-nodes")c.arenaNodes=cli_num(v);
        else if(a=="--root-width")c.width=cli_int(v,1,MAX);else if(a=="--depth")c.depth=cli_int(v,1,30);
        else if(a=="--size")c.size=cli_int(v,15,19);else if(a=="--rows")c.rows=cli_num(v);else if(a=="--seed")c.seed=cli_num(v);
        else if(a=="--rows-step")c.rowsStep=cli_num(v);else if(a=="--max-rows")c.maxRows=cli_num(v);
        else if(a=="--selfplay-positions"){c.selfPositions=cli_num(v);if(!c.selfPositions)throw std::runtime_error("position target must be positive");}
        else if(a=="--selfplay-positions-step")c.selfStep=cli_num(v);else if(a=="--max-selfplay-positions")c.maxSelfPositions=cli_num(v);
        else if(a=="--selfplay-max-games")c.selfMaxGames=cli_int(v,1,1000000);
        else if(a=="--start-teacher")c.startTeacher=cli_float(v,0,1);else if(a=="--end-teacher")c.endTeacher=cli_float(v,0,1);
        else if(a=="--lr")c.lr=cli_float(v,0,1);else if(a=="--optimizer"){if(v!="stable"&&v!="legacy")throw std::runtime_error("invalid optimizer");c.optimizer=v;}else if(a=="--outcome-weight")c.weight=cli_float(v,0,1);
        else if(a=="--architecture"){if(v!="keep"&&v!="x2")throw std::runtime_error("invalid architecture");c.upgrade=v=="x2";}
        else if(a=="--freeze-base")c.freezeBase=cli_int(v,0,1)!=0;
        else if(a=="--reanalyze-nodes")c.reanalyzeNodes=cli_num(v);else if(a=="--reanalyze-stride"){c.reanalyzeStride=cli_int(v,1,MAX);explicitStride=true;}else if(a=="--reanalyze-ratio"){c.reanalyzeRatio=cli_float(v,0,1);if(!c.reanalyzeRatio)throw std::runtime_error("reanalysis ratio must be positive");}
        else if(a=="--reanalyze-min-depth")c.reanalyzeMinDepth=cli_int(v,1,30);
        else if(a=="--policy-lr")c.policyLr=cli_float(v,0,1);else if(a=="--policy-outcome-weight")c.policyOutcome=cli_float(v,0,1);
        else if(a=="--teacher-scale")c.teacherScale=cli_float(v,1,32768);else if(a=="--self-scale")c.selfScale=cli_float(v,1,32768);
        else if(a=="--policy-temperature")c.temperature=cli_float(v,1,32768);else if(a=="--replay-gens")c.replayGens=cli_int(v,0,100);
        else if(a=="--replay-ratio")c.replayRatio=cli_float(v,0,1);else if(a=="--replay")c.externalReplay.emplace_back(v);
        else if(a=="--validation-ratio")c.validationRatio=cli_float(v,0,.5f);else if(a=="--validation-rows")c.validationRows=cli_num(v);
        else if(a=="--shuffle-buffer")c.shuffle=cli_int(v,1,65536);else if(a=="--adaptive-lr")c.adaptive=cli_int(v,0,1)!=0;
        else if(a=="--schedule"){if(v!="accepted"&&v!="generations")throw std::runtime_error("invalid schedule");c.acceptedSchedule=v=="accepted";}
        else if(a=="--promotion"){if(v!="strict"&&v!="dual")throw std::runtime_error("invalid promotion mode");c.dual=v=="dual";}
        else if(a=="--latest-threshold"){c.promotion.latest=cli_float(v,.5,1);explicitDualOption=true;}
        else if(a=="--reject-threshold"){c.promotion.reject=cli_float(v,0,.5);explicitDualOption=true;}
        else if(a=="--retry-games"){c.promotion.retryGames=cli_int(v,2,1000000);explicitDualOption=true;}
        else if(a=="--champion-every"){c.promotion.championEvery=cli_int(v,1,10000);explicitDualOption=true;}
        else if(a=="--threshold")c.threshold=cli_float(v,.5,1);else throw std::runtime_error("unknown loop option "+a);
    }if(explicitDualOption&&!c.dual)throw std::runtime_error("dual options require --promotion dual");if((c.selfPositions&&explicitGames)||(c.reanalyzeRatio&&explicitStride))throw std::runtime_error("choose --games or position target; choose reanalysis stride or ratio");run(c);return 0;
}
} // namespace curriculum
