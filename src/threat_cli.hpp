#pragma once
int threat_cli(int argc,char** argv){
    int size=15,depth=13;uint64_t nodes=100000;bool vct=false;std::string moves;
    for(int i=2;i<argc;++i){std::string a=argv[i];if(a=="--help"){std::cout<<"threat --moves 112,0,113,14,... [--mode vcf|vct --size 15 --depth 13 --nodes 100000]\nZero-based row-major cell indices in alternating move order.\n";return 0;}
        auto v=cli_arg(argc,argv,i);if(a=="--moves")moves=v;else if(a=="--size")size=cli_int(v,15,19);else if(a=="--depth")depth=cli_int(v,1,29);
        else if(a=="--nodes")nodes=cli_num(v);else if(a=="--mode"){if(v!="vcf"&&v!="vct")throw std::runtime_error("mode must be vcf or vct");vct=v=="vct";}
        else throw std::runtime_error("unknown threat option "+a);}
    if((size!=15&&size!=19)||!nodes)throw std::runtime_error("invalid board size or node budget");
    Board b;b.n=size;std::replace(moves.begin(),moves.end(),',',' ');std::istringstream in(moves);std::string token;
    while(in>>token){int m=cli_int(token,0,size*size-1);if(!b.legal(m)||b.win(m,b.side()))throw std::runtime_error("history illegal or terminal");b.play(m);}
    threat::Solver solver(b,nodes);auto proof=solver.attack(depth,vct);
    std::cout<<(vct?"VCT":"VCF")<<" "<<(proof.won?"PROVEN WIN":"UNKNOWN")<<" | nodes "<<solver.nodes<<" | exhausted "<<(solver.exhausted?"true":"false");
    if(proof.won){std::cout<<" | PV";for(int m:proof.pv)std::cout<<' '<<m;}
    std::cout<<'\n';return 0;
}
