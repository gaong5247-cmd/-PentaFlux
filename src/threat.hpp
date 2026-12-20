#pragma once
// Bounded AND/OR proof search for freestyle Gomoku. Only a proven win is
// returned; a failed, pruned or exhausted attempt is UNKNOWN, not a loss.
namespace threat {
struct Proof{bool won=false;std::vector<int> pv;};
struct Solver{
    using Clock=std::chrono::steady_clock;
    Board b;int attacker;uint64_t limit,nodes=0;bool exhausted=false;
    Clock::time_point deadline;const std::atomic_bool* cancel;
    Solver(Board board,uint64_t budget,Clock::time_point end=Clock::time_point::max(),const std::atomic_bool* stop=nullptr):
        b(board),attacker(board.side()),limit(budget),deadline(end),cancel(stop){}
    bool stopped(){
        if(nodes>=limit||(cancel&&cancel->load(std::memory_order_relaxed))||
           (deadline!=Clock::time_point::max()&&Clock::now()>=deadline))exhausted=true;
        return exhausted;
    }
    bool tick(){if(stopped())return false;++nodes;return true;}
    // Check a candidate via windows containing it. Gaps count, edges and
    // opponent stones invalidate a five-window.
    static bool potential(const Board& q,int m,int side,int stones){
        int x=m%q.n,y=m/q.n;
        for(int d=0;d<4;++d)for(int start=-4;start<=0;++start){
            int count=1;bool ok=true;
            for(int k=start;k<start+5;++k)if(k){int p=q.get(x+k*DX[d],y+k*DY[d]);if(p==3||p==3-side){ok=false;break;}count+=p==side;}
            if(ok&&count>=stones)return true;
        }return false;
    }
    static std::vector<int> wins(const Board& q,int side){
        std::vector<int> out;for(int m=0;m<q.n*q.n;++m)if(q.legal(m)&&q.win(m,side))out.push_back(m);return out;
    }
    // Any newly created immediate winning square must lie along a line
    // through the newly added stone, within four cells. Existing wins
    // can only be removed by occupying the winning square.
    static std::vector<int> newWins(const Board& q,int last,int side){
        std::vector<int> out;int x=last%q.n,y=last/q.n;
        for(int d=0;d<4;++d)for(int k=-4;k<=4;++k)if(k){
            int a=x+k*DX[d],c=y+k*DY[d];if(a>=0&&a<q.n&&c>=0&&c<q.n){int m=c*q.n+a;if(q.legal(m)&&q.win(m,side))out.push_back(m);}
        }return out;
    }
    // A selective VCT attacker filter: look for a related follow-up which
    // creates two different immediate winning squares. Its existence
    // alone is NOT a proof. Every legal defensive reply is searched below.
    bool hasThree(int last){
        int x=last%b.n,y=last/b.n;
        for(int d=0;d<4;++d)for(int k=-4;k<=4;++k)if(k){
            int a=x+k*DX[d],c=y+k*DY[d];if(a<0||a>=b.n||c<0||c>=b.n)continue;
            int m=c*b.n+a;if(!b.legal(m)||!potential(b,m,attacker,4))continue;
            if(!tick())return false;
            // Hypothetical attacker follow-up; neither side nor actual ply
            // changes, and this temporary placement is always restored.
            b.a[m]=attacker;auto w=newWins(b,m,attacker);b.a[m]=0;
            if(w.size()>=2)return true;
        }return false;
    }
    Proof attack(int remaining,bool vct,const std::array<bool,MAX>* blocked=nullptr){
        if(remaining<1||!tick())return {};
        if(b.side()!=attacker||b.ply>=b.n*b.n)return {};
        auto own=wins(b,attacker),enemy=wins(b,3-attacker);
        for(int m:own)if(!blocked||!(*blocked)[m])return {true,{m}};
        // A legal opponent winning square must be occupied this turn
        // unless we win immediately. Two distinct squares cannot be blocked.
        if(enemy.size()>1)return {};
        if(remaining<3)return {};
        auto moves=b.candidates();
        if(enemy.size()==1)moves={enemy.front()};
        std::vector<std::pair<int,int>> ranked;
        for(int m:moves){
            if(blocked&&(*blocked)[m])continue;
            bool four=potential(b,m,attacker,4);
            if(four||(vct&&remaining>=5&&potential(b,m,attacker,3)))
                ranked.push_back({(four?1000000:0)+heuristic(b,m,attacker),m});
        }
        std::stable_sort(ranked.begin(),ranked.end(),[](auto a,auto c){return a.first>c.first;});
        for(auto [rank,m]:ranked){
            bool four=rank>=1000000;
            if(!tick())return {};
            b.play(m);
            auto winning=newWins(b,m,attacker);
            // Relevant when a root blocklist excluded an existing winning square.
            for(int p:own)if(b.legal(p)&&std::find(winning.begin(),winning.end(),p)==winning.end())winning.push_back(p);
            Proof child;
            if(winning.size()>=2){
                // No opponent immediate win remains: all pre-existing
                // winning squares were checked before this attacker move.
                if(b.ply+2<=b.n*b.n)child={true,{winning[0],winning[1]}};
            }else if(winning.size()==1&&b.ply+1<b.n*b.n){
                int d=winning.front();b.play(d);auto p=attack(remaining-2,vct);b.undo(d);
                if(p.won){p.pv.insert(p.pv.begin(),d);child=std::move(p);}
            }else if(vct&&remaining>=5&&!four&&hasThree(m)){
                // AND node: EVERY legal reply, not only moves in the
                // neighborhood or on a guessed defense list, must lose.
                auto replies=b.candidates();std::array<bool,MAX> seen{};
                for(int d:replies)seen[d]=true;
                for(int d=0;d<b.n*b.n;++d)if(b.legal(d)&&!seen[d])replies.push_back(d);
                // Try likely defensive moves first to find refutations early.
                std::vector<std::pair<int,int>> ordered;ordered.reserve(replies.size());
                for(int d:replies)ordered.push_back({heuristic(b,d,attacker)+heuristic(b,d,3-attacker),d});
                std::stable_sort(ordered.begin(),ordered.end(),[](auto a,auto c){return a.first>c.first;});
                bool all=!replies.empty();std::vector<int> longest;
                for(auto [priority,d]:ordered){
                    (void)priority;
                    if(stopped()||b.win(d,3-attacker)){all=false;break;}
                    b.play(d);auto p=attack(remaining-2,true);b.undo(d);
                    if(!p.won){all=false;break;}
                    if(p.pv.size()+1>longest.size()){longest=p.pv;longest.insert(longest.begin(),d);}
                }
                if(all)child={true,std::move(longest)};
            }
            b.undo(m);
            if(child.won){child.pv.insert(child.pv.begin(),m);return child;}
            if(stopped())return {};
        }
        return {};
    }
};
// Keep the expensive proof stage out of empty and quiet early openings.
inline bool plausible(const Board& b,int stones){
    int c=b.side();if(b.ply<2*(stones-1)-1)return false;
    for(int m:b.candidates())if(Solver::potential(b,m,c,stones))return true;
    return false;
}
} // namespace threat
