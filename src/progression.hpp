#pragma once
// Dual curriculum: an exploratory training lineage and a protected official
// champion. All matches use distinct paired-opening seeds.
namespace progression {
struct Policy {float latest=.50f,reject=.47f;int retryGames=400,championEvery=5;};
enum class Local {Reject,Retry,Accept};
enum class Anchor {Rollback,Keep,Promote};
inline bool reaches(double score,double threshold){return score+1e-7>=threshold;}
Local local(double score,const Policy& p){
    if(reaches(score,p.latest))return Local::Accept;
    return reaches(score,p.reject)?Local::Retry:Local::Reject;
}
Anchor anchor(double score,const Policy& p,float threshold){
    if(reaches(score,threshold))return Anchor::Promote;
    return reaches(score,p.reject)?Anchor::Keep:Anchor::Rollback;
}
league::Result combined(league::Result a,const league::Result& b){
    a.wins+=b.wins;a.losses+=b.losses;a.draws+=b.draws;a.pairs+=b.pairs;return a;
}
bool same(const fs::path& a,const fs::path& b){return a==b||sp::fingerprint(a)==sp::fingerprint(b);}
struct Decision{
    fs::path latest,official;
    bool accepted=false,promoted=false,rollback=false;
    std::vector<fs::path> stages;
    bool advanced()const{return accepted&&!rollback;}
};
// Completed checkpoints bind all summaries by fingerprint. Read their exact
// counts and regenerate the summary instead of replaying thousands of games
// on every loop resume. Incomplete stages go through arena's normal full
// validation of previously published paired games.
league::Result stage(league::Config c,Decision& d,bool completed,const char* label){
    d.stages.push_back(c.out/"summary.txt");
    if(!completed){std::cout<<label<<'\n'<<std::flush;return league::arena(c);}
    if(league::readText(c.out/"manifest.txt")!=league::manifest(c))throw std::runtime_error("dual arena manifest differs");
    auto text=league::readText(c.out/"summary.txt");std::istringstream in(text);std::string w,l,dr,p;league::Result r;
    if(!(in>>w>>r.wins>>l>>r.losses>>dr>>r.draws>>p>>r.pairs)||w!="wins"||l!="losses"||dr!="draws"||p!="pairs"||
       r.wins<0||r.losses<0||r.draws<0||r.wins>c.games||r.losses>c.games||r.draws>c.games||
       r.wins+r.losses+r.draws!=c.games||r.pairs!=c.games/2||league::summary(c,r)!=text)
        throw std::runtime_error("invalid completed dual arena summary");
    return r;
}
template<class Run,class Equal>
Decision decideWith(league::Config primary,const fs::path& official,const Policy& p,float threshold,bool periodic,bool completed,Run run,Equal equal){
    const auto dir=primary.out.parent_path();
    Decision d{primary.champion,official,false,false,false,{}};
    primary.threshold=p.latest;
    auto result=run(primary,d,completed,"Latest evaluation");
    if(local(result.score(),p)==Local::Retry){
        auto retry=primary;retry.out=dir/"arena_retry";retry.games=p.retryGames;retry.seed=sp::seedGame(primary.seed,1);
        result=combined(result,run(retry,d,completed,"Borderline candidate: independent paired retry"));
        if(!completed)std::cout<<"Latest pooled score "<<result.score()<<" | games "<<2*result.pairs<<'\n'<<std::flush;
    }
    d.accepted=reaches(result.score(),p.latest);
    if(d.accepted)d.latest=primary.candidate;
    if(equal(d.latest,official))return d;

    bool strong=d.accepted&&reaches(result.score(),threshold);
    // Reuse actual head-to-head evidence only when the old latest IS the
    // official champion. Beating a different latest never promotes by itself.
    if(strong&&equal(primary.champion,official)){
        d.official=d.latest;d.promoted=true;return d;
    }
    if(periodic||strong){
        auto gate=primary;gate.champion=official;gate.candidate=d.latest;gate.out=dir/"arena_champion";
        gate.seed=sp::seedGame(primary.seed,2);gate.threshold=threshold;
        auto score=run(gate,d,completed,"Independent official champion evaluation");
        if(anchor(score.score(),p,threshold)==Anchor::Rollback){
            auto retry=gate;retry.out=dir/"arena_champion_retry";retry.games=p.retryGames;retry.seed=sp::seedGame(primary.seed,3);
            score=combined(score,run(retry,d,completed,"Possible lineage regression: independent confirmation"));
            if(!completed)std::cout<<"Champion pooled score "<<score.score()<<" | games "<<2*score.pairs<<'\n'<<std::flush;
        }
        switch(anchor(score.score(),p,threshold)){
            case Anchor::Promote:d.official=d.latest;d.promoted=true;break;
            case Anchor::Rollback:d.latest=official;d.rollback=true;break;
            case Anchor::Keep:break;
        }
    }
    return d;
}
Decision decide(league::Config primary,const fs::path& official,const Policy& p,float threshold,bool periodic,bool completed){
    return decideWith(primary,official,p,threshold,periodic,completed,stage,same);
}
void verifyOrCopy(const fs::path& source,const fs::path& dest,bool completed){
    if(!fs::exists(dest)){if(completed)throw std::runtime_error("missing dual generation model");league::copyModel(source,dest);}
    else if(!same(source,dest))throw std::runtime_error("dual generation model differs");
}
std::string checkpoint(const fs::path& prior,const fs::path& priorOfficial,const fs::path& candidate,const fs::path& latest,const fs::path& official,const Decision& d){
    std::ostringstream s;s<<"PFGEN2 "<<sp::fingerprint(prior)<<' '<<sp::fingerprint(priorOfficial)<<' '<<sp::fingerprint(candidate)<<' '
       <<sp::fingerprint(latest)<<' '<<sp::fingerprint(official)<<' '<<d.accepted<<' '<<d.promoted<<' '<<d.rollback<<'\n';
    for(auto& file:d.stages)s<<file.parent_path().filename().generic_string()<<' '<<sp::fingerprint(file)<<'\n';
    return s.str();
}
// Root aliases are expendable convenience copies; immutable generation
// snapshots and PFGEN2 are the authoritative state. Publish only after the
// checkpoint. Filesystem rename replaces a regular destination atomically.
void alias(const fs::path& source,const fs::path& dest){
    if(fs::exists(dest)&&same(source,dest))return;
    auto tmp=dest;tmp+=".partial";fs::copy_file(source,tmp,fs::copy_options::overwrite_existing);fs::rename(tmp,dest);
}
void regression(){
    Policy p;
    if(local(.469,p)!=Local::Reject||local(.47,p)!=Local::Retry||local(.499,p)!=Local::Retry||
       local(.5,p)!=Local::Accept||local(.55,p)!=Local::Accept||
       anchor(.469,p,.55f)!=Anchor::Rollback||anchor(.47,p,.55f)!=Anchor::Keep||
       anchor(.549,p,.55f)!=Anchor::Keep||anchor(.55,p,.55f)!=Anchor::Promote)throw std::runtime_error("dual threshold regression");
    league::Result first{190,210,0,200},extra{100,80,20,100};auto total=combined(first,extra);
    if(total.wins!=290||total.losses!=290||total.draws!=20||total.pairs!=300||local(total.score(),p)!=Local::Accept)
        throw std::runtime_error("dual weighted retry regression");
    // Scripted stage results exercise the actual decision routing without
    // claiming these are measured engine-strength results.
    auto scenario=[&](std::initializer_list<int> wins,bool periodic,fs::path previous="latest"){
        league::Config a;a.champion=previous;a.candidate="candidate";a.out="gen/arena";
        auto i=wins.begin();auto run=[&](const league::Config& c,Decision&,bool,const char*){
            if(i==wins.end())throw std::runtime_error("unexpected dual test stage");
            int w=*i++;return league::Result{w,c.games-w,0,c.games/2};
        };
        auto d=decideWith(a,"official",p,.55f,periodic,true,run,[](auto x,auto y){return x==y;});
        if(i!=wins.end())throw std::runtime_error("missing dual test stage");
        return d;
    };
    auto d=scenario({204},false);if(!d.advanced()||d.promoted||d.latest!="candidate"||d.official!="official")throw std::runtime_error("small improvement not retained");
    d=scenario({187},false);if(d.advanced()||d.latest!="latest")throw std::runtime_error("regressed candidate retained");
    d=scenario({190,210},false);if(!d.advanced()||d.promoted)throw std::runtime_error("borderline pooled acceptance");
    d=scenario({190,208},false);if(d.advanced())throw std::runtime_error("borderline pooled rejection");
    d=scenario({225,215},false);if(!d.advanced()||d.promoted)throw std::runtime_error("local win promoted against wrong opponent");
    d=scenario({225,220},false);if(!d.promoted||d.official!="candidate")throw std::runtime_error("official improvement not promoted");
    d=scenario({220},false,"official");if(!d.promoted)throw std::runtime_error("same-base direct promotion");
    d=scenario({205,180,185},true);if(!d.rollback||d.advanced()||d.latest!="official"||d.promoted)throw std::runtime_error("confirmed lineage regression not rolled back");
    d=scenario({205,180,215},true);if(d.rollback||!d.advanced()||d.promoted)throw std::runtime_error("unconfirmed regression rolled back");
    d=scenario({180,225},true);if(d.advanced()||!d.promoted||d.official!="latest")throw std::runtime_error("periodic latest promotion");
    std::cout<<"Dual promotion regression: threshold boundaries, weighted paired retry, official gate and confirmed rollback PASS\n";
}
} // namespace progression
