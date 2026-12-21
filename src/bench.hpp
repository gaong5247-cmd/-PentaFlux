#pragma once
int search_bench(int argc,char** argv){
    fs::path path;int positions=16,depth=8,width=24;uint64_t nodes=20000,seed=42;bool singlePV=false;
    for(int i=2;i<argc;++i){std::string a=argv[i];if(a=="--help"){std::cout<<"search-bench [--model FILE --positions 16 --nodes 20000 --depth 8 --root-width 24 --seed 42 --single-pv 0|1]\n";return 0;}auto v=cli_arg(argc,argv,i);
        if(a=="--model")path=v;else if(a=="--positions")positions=cli_int(v,1,10000);else if(a=="--nodes")nodes=cli_num(v);
        else if(a=="--depth")depth=cli_int(v,1,30);else if(a=="--root-width")width=cli_int(v,1,MAX);else if(a=="--seed")seed=cli_num(v);else if(a=="--single-pv")singlePV=cli_int(v,0,1);
        else throw std::runtime_error("unknown benchmark option "+a);}
    if(nodes<=uint64_t(width))throw std::runtime_error("nodes must exceed root width");
    Model model;if(!path.empty())model.load(path);std::mt19937_64 rng(seed);std::vector<Board> boards;
    for(int i=0;i<positions;++i){Board b;int length=8+int(rng()%7);for(int k=0;k<length;++k){auto moves=b.candidates();moves.erase(std::remove_if(moves.begin(),moves.end(),[&](int m){return b.win(m,b.side());}),moves.end());b.play(moves[rng()%moves.size()]);}boards.push_back(b);}
    for(int mode=0;mode<2;++mode){
        SearchOptions opts=mode?SearchOptions{}:SearchOptions{false,false,false,false,false,false};
        uint64_t total=0,hits=0,cuts=0,research=0,lmr=0,nulls=0,ncut=0,vcfn=0,vctn=0,vcfw=0,vctw=0;double depths=0;auto start=Search::Clock::now();
        for(auto& b:boards){Search s(b,model,nodes,0,nullptr,opts);s.root(depth,nullptr,width,singlePV);total+=s.nodes;depths+=s.completedDepth;hits+=s.ttHits;cuts+=s.ttCuts;research+=s.pvsResearch;lmr+=s.lmrReductions;nulls+=s.nullAttempts;ncut+=s.nullCuts;vcfn+=s.vcfNodes;vctn+=s.vctNodes;vcfw+=s.vcfWins;vctw+=s.vctWins;}
        double sec=std::max(.000001,std::chrono::duration<double>(Search::Clock::now()-start).count());
        std::cout<<std::fixed<<std::setprecision(3)<<(mode?"optimized":"baseline")<<" positions "<<positions<<" nodes "<<total
                 <<" seconds "<<sec<<" nps "<<total/sec<<" mean_depth "<<depths/positions<<" tt_hits "<<hits<<" tt_cuts "<<cuts
                 <<" pvs_research "<<research<<" lmr "<<lmr<<" null_attempts "<<nulls<<" null_cuts "<<ncut<<" vcf_nodes "<<vcfn<<" vcf_wins "<<vcfw<<" vct_nodes "<<vctn<<" vct_wins "<<vctw<<'\n';
    }return 0;
}
