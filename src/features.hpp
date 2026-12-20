#pragma once
// DPL-X2 residual features. All local lines are centered on a friendly stone
// (real or hypothetical). Short and medium patterns and their unordered short
// pairs are exact indices; the additional long pair bank is still hashed.
namespace x2 {
constexpr unsigned SHORT=256, MEDIUM=4096, SHORT_PAIR=SHORT*(SHORT+1)/2, TACTIC=1296, LONG_PAIR=1u<<18;
constexpr unsigned S=0,M=S+SHORT,P=M+MEDIUM,T=P+SHORT_PAIR,L=T+TACTIC,COUNT=L+LONG_PAIR;
constexpr float SCALE=.5f;
constexpr int FEATURES=21;
using Keys=std::array<unsigned,FEATURES>;
enum Threat:unsigned {Quiet,Latent,Three,Four,DoubleWin,Five};
inline unsigned reverse(unsigned v,int cells){unsigned r=0;for(int i=0;i<cells;++i){r=(r<<2)|(v&3);v>>=2;}return r;}
inline unsigned canonical(unsigned v,int cells){return std::min(v,reverse(v,cells));}
// Analyze only five-cell windows containing the center. A four counts
// DISTINCT completion squares; a three has a follow-up creating two such
// squares on this line. This describes local freestyle geometry, not proof.
inline unsigned classify(unsigned f){
    unsigned own=16,empty=0;
    for(int k=0,j=0;k<9;++k)if(k!=4){unsigned v=(f>>(2*j++))&3;if(v==1)own|=1u<<k;else if(v==0)empty|=1u<<k;}
    auto holes=[&](unsigned stones,unsigned spaces){unsigned wins=0;for(unsigned k=0;k<5;++k){unsigned w=31u<<k;if(((stones|spaces)&w)!=w)continue;unsigned e=spaces&w;if(e&&!(e&(e-1)))wins|=e;}return wins;};
    for(unsigned k=0;k<5;++k)if((own&(31u<<k))==(31u<<k))return Five;
    unsigned w=holes(own,empty);if(w)return (w&(w-1))?DoubleWin:Four;
    bool latent=false;
    for(unsigned k=0;k<5;++k){unsigned window=31u<<k;if(((own|empty)&window)!=window)continue;unsigned e=empty&window;
        if(std::popcount(e)==2)latent=true;}
    if(!latent)return Quiet;
    for(unsigned e=empty;e;e&=e-1){unsigned bit=e&(~e+1u);unsigned z=holes(own|bit,empty^bit);if(z&&(z&(z-1)))return Three;}
    return Latent;
}
struct Local {uint16_t medium;uint8_t shortCode,threat;};
inline const auto& lut(){static const auto table=[](){std::array<Local,TABLE> a{};for(unsigned i=0;i<TABLE;++i)a[i]={uint16_t(canonical((i>>2)&4095,6)),uint8_t(canonical((i>>4)&255,4)),uint8_t(classify(i))};return a;}();return table;}
inline unsigned exactPair(unsigned a,unsigned b){if(a>b)std::swap(a,b);return b*(b+1)/2+a;}
inline unsigned longPair(unsigned a,unsigned b){if(a>b)std::swap(a,b);uint32_t h=(a<<16)|b;h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;return h&(LONG_PAIR-1);}
inline unsigned combo(std::array<unsigned,4> t){auto order=[&](int a,int b){if(t[a]>t[b])std::swap(t[a],t[b]);};order(0,1);order(2,3);order(0,2);order(1,3);order(1,2);return ((t[0]*6+t[1])*6+t[2])*6+t[3];}
inline Keys keys(const Codes& f){
    Keys k{};std::array<unsigned,4> s{},t{};const auto& a=lut();
    for(int i=0;i<4;++i){auto q=a[f[i]];s[i]=q.shortCode;t[i]=q.threat;k[i]=S+s[i];k[4+i]=M+q.medium;}
    int n=8;for(int i=0;i<4;++i)for(int j=i+1;j<4;++j){k[n]=P+exactPair(s[i],s[j]);k[n+6]=L+longPair(f[i],f[j]);++n;}
    k[20]=T+combo(t);return k;
}
inline float sum(const std::vector<float>& w,const Keys& k){
#if defined(__AVX2__) || defined(_M_AVX2)
    __m256 v=_mm256_setzero_ps();for(int i=0;i<16;i+=8){auto ix=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k.data()+i));v=_mm256_add_ps(v,_mm256_i32gather_ps(w.data(),ix,4));}
    __m128 s=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));s=_mm_hadd_ps(s,s);s=_mm_hadd_ps(s,s);float z=_mm_cvtss_f32(s);
    for(int i=16;i<FEATURES;++i)z+=w[k[i]];
    return SCALE*z;
#else
    float z=0;for(unsigned i:k)z+=w[i];return SCALE*z;
#endif
}
}
