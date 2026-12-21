#pragma once

namespace proto {
using U64=uint64_t;
constexpr const char* VERSION="0.8.4";
std::string upper(std::string s){for(char& c:s)c=char(std::toupper(static_cast<unsigned char>(c)));return s;}
std::string lower(std::string s){for(char& c:s)c=char(std::tolower(static_cast<unsigned char>(c)));return s;}
std::string trim(std::string s){auto a=s.find_first_not_of(" \t\r\n");if(a==std::string::npos)return {};return s.substr(a,s.find_last_not_of(" \t\r\n")-a+1);}
void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
int integer(const std::string& s){size_t n=0;int v=std::stoi(s,&n);require(n==s.size(),"invalid integer");return v;}
U64 number(const std::string& s){require(!s.empty()&&s.find_first_not_of("0123456789")==std::string::npos,"invalid nonnegative integer");size_t n=0;auto v=std::stoull(s,&n);require(n==s.size(),"invalid integer");return v;}
int getInt(std::istringstream& in){std::string s;require(bool(in>>s),"missing integer");return integer(s);}
U64 getNum(std::istringstream& in){std::string s;require(bool(in>>s),"missing integer");return number(s);}
std::string getWord(std::istringstream& in){std::string s;require(bool(in>>s),"missing argument");return s;}
int coord(int x,int y,int n){require(x>=0&&x<n&&y>=0&&y<n,"coordinate outside board");return y*n+x;}
int xy(const std::string& s,int n){std::istringstream v(s);int x,y;char c;require(bool(v>>x>>c>>y)&&c==',',"invalid coordinate");std::string extra;require(!(v>>extra),"invalid coordinate");return coord(x,y,n);}
std::string xyText(int m,int n){return std::to_string(m%n)+","+std::to_string(m/n);}
constexpr const char* COLS="ABCDEFGHJKLMNOPQRSTUVWXYZ";
int vertex(std::string s,int n){s=upper(s);require(s.size()>=2,"invalid vertex");auto i=std::string(COLS).find(s[0]);require(i!=std::string::npos&&i<size_t(n),"invalid vertex");int y=integer(s.substr(1));return coord(int(i),n-y,n);}
std::string vertexText(int m,int n){return std::string(1,COLS[m%n])+std::to_string(n-m/n);}
int color(std::string s){s=lower(s);if(s=="b"||s=="black")return 1;if(s=="w"||s=="white")return 2;throw std::runtime_error("invalid color");}
struct Game {
    Board b;std::vector<int> history;int winner=0;
    void reset(int n){require(n==15||n==19,"unsupported board size (15 or 19)");b=Board{};b.n=n;history.clear();winner=0;}
    void play(int m){require(!winner&&b.ply<b.n*b.n,"game is over");require(b.legal(m),"illegal move");int c=b.side();if(b.win(m,c))winner=c;b.play(m);history.push_back(m);}
    void undo(){require(!history.empty(),"board is empty");b.undo(history.back());history.pop_back();winner=0;}
    void playColor(int c,int m){require(c==b.side(),"wrong side to move");play(m);}
    std::string show()const{std::ostringstream o;o<<'\n';for(int y=0;y<b.n;++y){o<<std::setw(2)<<b.n-y<<' ';for(int x=0;x<b.n;++x){int c=b.a[y*b.n+x];o<<(c==1?'X':c==2?'O':'.')<<' ';}o<<b.n-y<<'\n';}o<<"   ";for(int x=0;x<b.n;++x)o<<COLS[x]<<' ';return o.str();}
};
struct Limits {
    U64 nodeLimit=20000, turnMs=0,matchMs=0,timeLeftMs=0; bool timeLeftSet=false;
    int depth=6,detail=0;
    U64 nodes()const{return nodeLimit?nodeLimit:std::numeric_limits<U64>::max();}
    U64 millis()const{U64 result=turnMs;if(timeLeftSet||matchMs){U64 remain=timeLeftSet?timeLeftMs:matchMs;U64 share=std::max<U64>(1,remain/20);result=result?std::min(result,share):share;}return std::min<U64>(result,86400000);}
};
std::vector<std::string> blockLines(std::istream& input){std::string line;std::vector<std::string> out;bool tooMany=false;while(std::getline(input,line)){line=trim(line);if(upper(line)=="DONE"){require(!tooMany,"too many board entries");return out;}if(!line.empty()){if(out.size()<MAX)out.push_back(line);else tooMany=true;}}throw std::runtime_error("missing DONE");}
Game loadBoard(const std::vector<std::string>& lines,int size,bool ordered){Game g;g.reset(size);std::array<bool,MAX> used{};std::vector<std::pair<int,int>> all;std::vector<int> mine,opp;
    for(const auto& l:lines){std::istringstream in(l);int x,y,c;char a,b;std::string tail;require(bool(in>>x>>a>>y>>b>>c)&&a==','&&b==','&&!(in>>tail),"invalid BOARD row");require(c==1||c==2,"walls/pass unsupported");int m=coord(x,y,size);require(!used[m],"duplicate BOARD coordinate");used[m]=true;all.push_back({m,c});(c==1?mine:opp).push_back(m);}
    if(ordered){int first=all.empty()?1:all.front().second;for(auto [m,c]:all){require(c==(g.b.side()==1?first:3-first),"YXBOARD must alternate colors");g.play(m);}}
    else{require(mine.size()==opp.size()||opp.size()==mine.size()+1,"invalid BOARD counts");auto& black=mine.size()==opp.size()?mine:opp;auto& white=mine.size()==opp.size()?opp:mine;for(size_t i=0;i<black.size();++i){g.play(black[i]);if(i<white.size())g.play(white[i]);}}
    return g;
}
void detail(const Search& s,const std::vector<RootLine>& lines,int count,int mode,int n){if(lines.empty()||mode==0)return;int k=std::min<int>(count,int(lines.size()));auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(Search::Clock::now()-s.start).count();if(mode&2){for(int i=0;i<k;++i){auto& l=lines[i];std::cout<<"INFO PV "<<i<<'\n'<<"INFO NUMPV "<<k<<'\n'<<"INFO DEPTH "<<s.completedDepth<<'\n'<<"INFO SELDEPTH "<<l.pv.size()<<'\n'<<"INFO NODES "<<l.nodes<<'\n'<<"INFO TOTALNODES "<<s.nodes<<'\n'<<"INFO TOTALTIME "<<ms<<'\n'<<"INFO SPEED "<<(ms?s.nodes*1000/ms:0)<<'\n'<<"INFO EVAL "<<l.score<<'\n'<<"INFO WINRATE "<<1.0/(1.0+std::exp(-std::clamp(l.score/600.0,-30.0,30.0)))<<'\n'<<"INFO BESTLINE";for(int m:l.pv)std::cout<<' '<<xyText(m,n);std::cout<<"\nINFO PV DONE\n";}}if(mode&1)std::cout<<"MESSAGE REALTIME REFRESH\nMESSAGE REALTIME BEST "<<xyText(lines[0].move,n)<<'\n';}
} // namespace proto

int piskvork(Model& model,bool yixin){using namespace proto;Game g;Limits limits;std::array<bool,MAX> blocked{};bool started=false,supported=true;std::thread worker;std::atomic_bool cancel{false},closing{false};
    auto join=[&]{if(worker.joinable())worker.join();};auto stop=[&]{cancel.store(true);join();};
    auto fail=[](const std::string& s){std::cout<<"ERROR "<<s<<'\n'<<std::flush;};
    auto answer=[&](int nbest=1){require(started,"game not started");require(supported,"only freestyle rule 0 supported");require(!g.winner&&g.b.ply<g.b.n*g.b.n,"game is over");join();cancel=false;worker=std::thread([&,nbest]{try{Search s(g.b,model,limits.nodes(),limits.millis(),&cancel);auto lines=s.root(limits.depth,&blocked,0,nbest<=1);if(closing)return;if(lines.empty()){fail("no legal unblocked moves");return;}if(yixin)detail(s,lines,nbest,limits.detail,g.b.n);int m=lines[0].move;g.play(m);if(limits.timeLeftSet){auto used=U64(std::chrono::duration_cast<std::chrono::milliseconds>(Search::Clock::now()-s.start).count());limits.timeLeftMs=used>=limits.timeLeftMs?0:limits.timeLeftMs-used;}std::cout<<xyText(m,g.b.n)<<'\n'<<std::flush;}catch(const std::exception& e){if(!closing)fail(e.what());}});};
    std::string line;while(std::getline(std::cin,line)){std::istringstream in(line);std::string cmd;if(!(in>>cmd))continue;cmd=upper(cmd);if(cmd=="STOP"||cmd=="YXSTOP"){stop();continue;}if(cmd=="END"){closing=true;stop();return 0;}join();try{
        if(cmd=="START"||cmd=="RECTSTART"){int n=getInt(in);if(cmd=="RECTSTART")throw std::runtime_error("rectangular boards unsupported");g.reset(n);blocked.fill(false);started=true;std::cout<<"OK\n";}
        else if(cmd=="RESTART"){require(started,"game not started");g.reset(g.b.n);blocked.fill(false);std::cout<<"OK\n";}
        else if(cmd=="ABOUT")std::cout<<"name=\"PentaFlux\", version=\""<<VERSION<<"\", author=\"PentaFlux\", country=\"KR\"\n";
        else if(cmd=="INFO"){std::string k=upper(getWord(in));if(k=="RULE"){supported=getInt(in)==0;if(!supported)fail("only freestyle rule 0 supported");}else if(k=="MAX_NODE")limits.nodeLimit=getNum(in);else if(k=="MAX_DEPTH")limits.depth=std::clamp(getInt(in),1,30);else if(k=="START_DEPTH"){(void)getInt(in);}else if(k=="SHOW_DETAIL")limits.detail=std::clamp(getInt(in),0,3);else if(k=="TIMEOUT_TURN")limits.turnMs=getNum(in);else if(k=="TIMEOUT_MATCH")limits.matchMs=getNum(in);else if(k=="TIME_LEFT"){limits.timeLeftMs=getNum(in);limits.timeLeftSet=limits.timeLeftMs!=2147483647;}else if(k=="THREAD_NUM"){if(getNum(in)!=1)std::cout<<"MESSAGE only one search thread implemented\n";}else if(k=="MAX_MEMORY"||k=="HASH_SIZE"||k=="CAUTION_FACTOR"||k=="PONDERING"||k=="USEDATABASE")std::cout<<"MESSAGE option not implemented: "<<k<<'\n';}
        else if(cmd=="YXSHOWINFO"){yixin=true;std::cout<<"MESSAGE PentaFlux "<<VERSION<<"\nMESSAGE INFO MAX_THREAD_NUM 1\nMESSAGE INFO MAX_HASH_SIZE 0\n";}
        else if(cmd=="YXHASHCLEAR"||cmd=="YXSHOWHASHUSAGE")std::cout<<"MESSAGE search-local transposition table; no persistent hash\n";
        else if(cmd=="BOARD"||cmd=="YXBOARD"){auto rows=blockLines(std::cin);require(started,"game not started");require(supported,"only freestyle rule 0 supported");g=loadBoard(rows,g.b.n,cmd=="YXBOARD");if(cmd=="BOARD")answer();else yixin=true;}
        else if(cmd=="YXBLOCK"||cmd=="YXBLOCKUNDO"){auto rows=blockLines(std::cin);require(started,"game not started");auto copy=blocked;for(const auto& r:rows)copy[xy(r,g.b.n)]=cmd=="YXBLOCK";blocked=copy;}
        else if(cmd=="YXBLOCKRESET")blocked.fill(false);
        else if(cmd=="YXSHOWFORBID"){require(supported,"only freestyle rule 0 supported");std::cout<<"FORBID .\n";}
        else if(cmd=="BEGIN"){require(started&&g.b.ply==0,"game not started or board is not empty");answer();}
        else if(cmd=="TURN"){require(started&&supported,"game not started or rule unsupported");g.play(xy(getWord(in),g.b.n));answer();}
        else if(cmd=="TAKEBACK"){require(started,"game not started");int m=xy(getWord(in),g.b.n);require(!g.history.empty()&&g.history.back()==m,"not last move");g.undo();std::cout<<"OK\n";}
        else if(cmd=="YXNBEST"){yixin=true;int n=getInt(in);require(n>=1,"invalid NBEST count");answer(std::min(n,361));}
        else if(cmd=="YXSEARCHDEFEND"){yixin=true;answer(g.b.n*g.b.n);}
        else if(cmd=="TRACEBOARD"){require(started,"game not started");State s(g.b,model);std::cout<<"MESSAGE PentaFlux DPL-X eval (side to move): "<<s.eval()<<'\n';}
        else if(cmd=="LOADMODEL"){std::string p;std::getline(in,p);p=trim(p);require(!p.empty(),"missing model path");Model replacement;replacement.load(p);model=std::move(replacement);std::cout<<"MESSAGE model loaded\n";}
        else if(cmd=="SWAP2BOARD"){(void)blockLines(std::cin);fail("Swap2 rule not supported");}
        else if(cmd.rfind("YX",0)==0)fail("unsupported YixinBoard command: "+cmd);
        else std::cout<<"UNKNOWN\n";
    }catch(const std::exception& e){fail(e.what());}std::cout<<std::flush;}join();return 0;}

int gtp(Model& model){using namespace proto;Game g;Limits limits;std::array<U64,3> times{};std::array<bool,3> timed{};U64 byo=0;std::vector<std::string> commands={"protocol_version","name","version","known_command","list_commands","quit","boardsize","clear_board","komi","play","genmove","reg_genmove","undo","showboard","time_settings","time_left","final_score","set_nodes","set_depth","rules"};
    auto known=[&](const auto& c){return std::find(commands.begin(),commands.end(),c)!=commands.end();};
    std::string line;while(std::getline(std::cin,line)){auto hash=line.find('#');if(hash!=std::string::npos)line.resize(hash);std::istringstream in(line);std::string cmd,id;if(!(in>>cmd))continue;if(cmd.find_first_not_of("0123456789")==std::string::npos){id=cmd;if(!(in>>cmd))cmd="";}cmd=lower(cmd);std::string result;bool ok=true,quit=false;try{
        if(cmd=="protocol_version")result="2";else if(cmd=="name")result="PentaFlux";else if(cmd=="version")result=VERSION;else if(cmd=="known_command")result=known(lower(getWord(in)))?"true":"false";else if(cmd=="list_commands"){for(const auto& c:commands){if(!result.empty())result+='\n';result+=c;}}else if(cmd=="quit")quit=true;
        else if(cmd=="boardsize")g.reset(getInt(in));else if(cmd=="clear_board")g.reset(g.b.n);else if(cmd=="komi"){auto arg=getWord(in);size_t n=0;double k=std::stod(arg,&n);require(n==arg.size()&&std::isfinite(k),"invalid komi");(void)k; /* GTP compatibility only; komi has no effect in Gomoku. */}else if(cmd=="rules"){std::string arg;if(in>>arg)require(lower(arg)=="freestyle","only freestyle supported");result="freestyle";}
        else if(cmd=="play"){int c=color(getWord(in));g.playColor(c,vertex(getWord(in),g.b.n));}
        else if(cmd=="genmove"||cmd=="reg_genmove"){int c=color(getWord(in));require(c==g.b.side(),"wrong side to move");if(g.winner||g.b.ply==g.b.n*g.b.n)throw std::runtime_error("game is over");U64 ms=timed[c]?(times[c]?std::max<U64>(1,times[c]/20):std::max<U64>(1,byo)):limits.turnMs;Search s(g.b,model,limits.nodes(),ms);auto lines=s.root(limits.depth,nullptr,0,true);require(!lines.empty(),"no legal moves");int m=lines[0].move;result=vertexText(m,g.b.n);if(cmd=="genmove")g.play(m);}
        else if(cmd=="undo")g.undo();else if(cmd=="showboard")result=g.show();else if(cmd=="time_settings"){auto seconds=getNum(in);auto overtime=getNum(in);auto stones=getNum(in);require(seconds<=86400&&overtime<=86400,"time too large");byo=overtime*1000/std::max<U64>(1,stones);limits.turnMs=seconds?std::max<U64>(1,seconds*1000/20):byo;timed.fill(false);}else if(cmd=="time_left"){int c=color(getWord(in));auto sec=getNum(in);auto stones=getNum(in);require(sec<=86400,"time too large");times[c]=sec*1000;timed[c]=true;if(stones&&sec)times[c]=std::max<U64>(1,times[c]/stones*20);}
        else if(cmd=="final_score"){if(g.winner)result=g.winner==1?"B+1":"W+1";else if(g.b.ply==g.b.n*g.b.n)result="0";else throw std::runtime_error("game is not finished");}
        else if(cmd=="set_nodes")limits.nodeLimit=getNum(in);else if(cmd=="set_depth")limits.depth=std::clamp(getInt(in),1,30);else throw std::runtime_error("unknown command");
    }catch(const std::exception& e){ok=false;result=e.what();}std::cout<<(ok?'=':'?')<<id;if(!result.empty()&&result.front()!='\n')std::cout<<' ';std::cout<<result<<"\n\n"<<std::flush;if(quit)return 0;}return 0;}
