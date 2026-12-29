// Release generator: Xe-HPG, 64 queries x 32 keys, bf16, 128 threads x 16 SGs.
//
// Emits two configurations with the same 9-argument split-attention ABI:
//   * D=128 (default)
//   * D=64 (--d64): heads are zero-padded into the D128 planes; the kernel simply skips
//     the zero upper half. This is the padded-D128 D64 mode, not a native D64 layout.
//     A native D64 kernel is tracked in release/TODO.md.
// The int8 QK experiments are not part of this release.
// Build against release/third_party/ngen (oneDNN v3.15-rc).
#define NGEN_SAFE
#define NGEN_NO_OP_NAMES
#include "ngen_elf.hpp"
#include <filesystem>
#include <fstream>
#include <string>
#include <stdexcept>
#include <cstdio>
using namespace ngen;
int g_macroCount = 0;
namespace fs=std::filesystem;
enum class Probe { wide, rolling, sharedSlots };
enum class VMode { slots, tile, front, striped };
enum class QMode { q8, copy8, copy16, shadow8, shadow16 };
enum class NextK { original, mapped, tail, beforePV, beforeBarrier };
enum class Segment { whole, first, middle, last };
enum class Prob { original, pair8, pack8, sub16, exp16, both16 };
struct Alu { std::string name; int scoreWidth; int oWidth; Prob prob; };
enum class PIssue { direct, addr, burst, expGroup, beforeSum, afterK, beforeK };
enum class FirstP { stock, relocated, prepared, alpha, peer, split, published };
enum class ThirdP { normal, beforePV, afterK, beforeK, afterM0, afterM1, afterM2, afterScaleM3, midScaleM0, afterScaleM0 };
enum class AlphaLoad { original, late, postP, preP };
enum class OOrder { linear, grouped, postExp, half, expHalf, justInTime, lead };
struct OScale { AlphaLoad load; OOrder order; bool lazy; };
struct Handoff {
    const char *name;
    int pairsPerLane, readPairs, writePairs;
    bool swizzled;
};
enum class RoundP { stock, wordbit, bfstage, bfdirect };
enum class QKInit { zero8, zero16, null0 };
enum class MaxTree { adjacent, fold8, fold16 };
enum class ScorePlace { scaled, store, fence, signal };
enum class PVGrouping { native, order, ready, quad0, quad1, quad };
enum class PanelTiming { late, mid, spread, midPV, splitJIT };
struct SecondScale { int perBlock=0; bool bulk=false; bool capFirst=false; };
enum class LowPack { original, tail, gap, spread };
enum class HighPack { tail, mid, front };
enum class Addr { legacy, fused, tile, carry };
class Fused : public ELFCodeGenerator<HW::XeHPG> {
    RoundP rounding;
    Addr kAddr=Addr::legacy, vAddr=Addr::legacy;
    CacheSettingsLSC kCache=CacheSettingsLSC::Default, vCache=CacheSettingsLSC::Default;
    CacheSettingsLSC checkpointCache=CacheSettingsLSC::Default;
    LowPack lowPack=LowPack::original;
    HighPack highPack=HighPack::tail;
    SecondScale secondScale;
    PanelTiming panelTiming=PanelTiming::late;
    PVGrouping grouping=PVGrouping::native;
    MaxTree maxTree=MaxTree::adjacent;
    ScorePlace scorePlace=ScorePlace::scaled;
    QKInit qkInit=QKInit::zero8;
    bool packedSum=false;
    Alu alu;
    OScale os;
    Handoff handoff;
    PIssue pIssue;
    FirstP firstP;
    ThirdP thirdP;
    bool preparedP() const { return firstP!=FirstP::stock && firstP!=FirstP::relocated; }
    Probe probe;
    VMode vmode;
    QMode qmode;
    int kDepth;
    Segment segment;
    int stateWidth;
    NextK nextK;
    int prefix;
    // D64 = bf16 heads of 64 dims zero-padded into the D128 planes. The low 64 dims are
    // the first four k16 blocks and the first two 32-d output chunks, so the kernel can
    // skip the all-zero upper half while keeping the D128 ABI, plane formats, SG role map,
    // register/SLM plans and state/ml/den strides. This is not a native D64 layout.
    bool d64=false;
    // GQA mode: the 64-row block is 8 query tokens x 8 head slots (row = head*8 + token).
    // One SG pair owns one head slot; lane = token. `phasecode` carries valid_len and
    // each workgroup processes key tiles [0, groupID/4] with the last tile causally
    // masked. This is the only mode that masks scores; production H3 is unchanged.
    bool gqa=false;
    int kSteps() const { return d64 ? 4 : 8; }
    bool usesLowWindow() const { return qmode==QMode::copy8 || qmode==QMode::copy16; }
    bool earlyAddress() const {
        return vmode==VMode::front || vmode==VMode::striped;
    }
    DataSpecLSC word=DataSizeLSC::D32;
    AddressBase shared=AddressBase::createSLM();
    AddressBase surface(const char* name) { return AddressBase::createBTS(getArgumentSurface(name)); }
    void publish() { slmfence(r3); mov(8,null.ud(),r3.ud()); barrier(r2); }
    void init() {
        prologue();
        mov(8,r14.ud(),getLocalID(0).uw(0)(1));
        mov(1,r7.ud(0),getArgument("iters")); mov(1,r7.ud(2),getGroupID(0)); mov(1,r7.ud(3),0u);
        // High 16 bits of `iters` are the first absolute tile; they are unused by `whole`.
        if(segment!=Segment::whole) {
            shr(1,r7.ud(4),r7.ud(0),16);
            shl(1,r7.ud(4),r7.ud(4),13);
        }
        // Low 16 bits are the segment length n (tiles per segment), for every variant
        // including `whole`. `phasecode` (argument 8) is retired: the tile counters wrap
        // with an explicit comparison against n, so the old power-of-two-minus-one tile
        // mask - and its 10-bit truncation at 1024 tiles, which silently aliased the K/V
        // of tiles >= 1024 - is gone. The argument slot stays in the ABI so existing
        // callers keep working unchanged.
        and_(1,r7.ud(0),r7.ud(0),0xffffu);
        if(gqa) {
            // `iters` is unused in GQA. The tile count is derived from the token block:
            // tiles [0, wg/4], with tile wg/4 the causal diagonal tile.
            mov(1,r7.ud(6),getArgument("phasecode")); // valid_len
            shr(1,r7.ud(0),r7.ud(2),2);
            add(1,r7.ud(0),r7.ud(0),1u);
        }
        shr(1,r5.ud(0),r14.ud(0),3);
        and_(1,r5.ud(3),r5.ud(0),3u);  // PV column
        and_(1,r5.ud(4),r5.ud(0),7u);  // QK column
        and_(1,r5.ud(5),r5.ud(0),1u); shl(1,r5.ud(5),r5.ud(5),7);
        shr(1,r5.ud(1),r5.ud(0),3); shl(1,r5.ud(1),r5.ud(1),12);
        shl(1,r3.ud(0),r5.ud(5),1);add(1,r5.ud(1),r5.ud(1),r3.ud(0)); // K partition, role
        shr(1,r5.ud(2),r5.ud(0),2); shl(1,r5.ud(2),r5.ud(2),11);
        add(1,r5.ud(2),r5.ud(2),r3.ud(0));
        // Production: K and V are separate surfaces, both starting at offset 0 and
        // holding the 1024 tiles of one head (8 MiB each). The per-segment first tile
        // is added from `iters` (high 16 bits), exactly as in the frozen shape.
        if(segment!=Segment::whole) {
            add(1,r5.ud(1),r5.ud(1),r7.ud(4));
            add(1,r5.ud(2),r5.ud(2),r7.ud(4));
        }
        if(kAddr==Addr::tile || kAddr==Addr::carry)
            add(1,r5.ud(1),r5.ud(1),0u);
        // Q: the workgroup's own 16 KiB panel block (8 k16 x 8 query-block panels).
        // Read once per dispatch, so it must not displace the K/V L2 window, and the 16
        // messages (8 dwords per lane = 128 B per SG) are issued before any store so the
        // four DRAM latencies overlap instead of serialising behind a load->store chain.
        {
            auto spec = word(8);
            shl(1,r4.ud(0),r7.ud(2),14); // groupID * 16384
            shl(8,r1.ud(),r14.ud(),5);   // 32 B per lane
            // A dwordx8 message needs eight consecutive GRFs, so the four payloads are
            // r96, r104, r112 and r120 (all dead before the loop; r120 is only re-armed
            // with the local ID at the end of init()).
            // D64: only the low 8 KiB of the panel (k16 0..3 = d 0..63) is real; the
            // upper half is zero padding and is neither loaded nor staged.
            const unsigned qBytes=d64 ? 8192u : 16384u;
            for(unsigned off=0;off<qBytes;off+=4096) {
                add(8,r2.ud(),r1.ud(),off);
                add(8,r2.ud(),r2.ud(),r4.ud(0));
                load(8,GRF(96+8*(off/4096)),spec,surface("q"),r2);
            }
            for(unsigned off=0;off<qBytes;off+=4096) {
                add(8,r2.ud(),r1.ud(),off);
                store(8,word(8),shared,r2,GRF(96+8*(off/4096)));
            }
        }
        publish();
        and_(8,r15.ud(),r14.ud(),7u); shl(8,r15.ud(),r15.ud(),3);
        shl(1,r3.ud(0),r5.ud(4),8);add(8,r1.ud(),r15.ud(),r3.ud(0));
        shl(1,r3.ud(0),r5.ud(3),6);add(8,r1.ud(),r1.ud(),r3.ud(0)); // Q, owner c%4
        if(handoff.swizzled && handoff.pairsPerLane<=1) {
            mul(1,r3.ud(0),r5.ud(3),576u);add(8,r6.ud(),r15.ud(),r3.ud(0)); // PV reader
            shl(1,r3.ud(0),r5.ud(0),8);add(8,r8.ud(),r15.ud(),r3.ud(0));
            shr(1,r3.ud(0),r5.ud(4),1);shl(1,r3.ud(0),r3.ud(0),6);
            add(8,r8.ud(),r8.ud(),r3.ud(0)); // P writer, owner floor(c/2)
        } else {
            // In each 256-byte panel, pack adjacent pairs belonging to one lane.
            const int shift=handoff.pairsPerLane==4 ? 2 : (handoff.pairsPerLane==2 ? 1 : 0);
            if(shift) shl(8,r2.ud(),r15.ud(),shift);
            const auto laneBase=shift ? r2.ud() : r15.ud();
            shl(1,r3.ud(0),r5.ud(3),9);add(8,r6.ud(),laneBase,r3.ud(0));
            shl(1,r3.ud(0),r5.ud(0),8);add(8,r8.ud(),laneBase,r3.ud(0));
            if(handoff.swizzled) {
                // Rotate 64-byte quarters within each 256-byte producer panel.
                shl(1,r3.ud(0),r5.ud(3),6);xor_(8,r6.ud(),r6.ud(),r3.ud(0));
                shr(1,r3.ud(0),r5.ud(4),1);shl(1,r3.ud(0),r3.ud(0),6);
                xor_(8,r8.ud(),r8.ud(),r3.ud(0));
            }
        }
        shl(8,r9.ud(),r14.ud(),2);add(8,r9.ud(),r9.ud(),26624u); // partial max/sum
        shr(8,r12.ud(),r15.ud(),1);shl(1,r3.ud(0),r5.ud(3),6);
        add(8,r12.ud(),r12.ud(),r3.ud(0));add(8,r12.ud(),r12.ud(),24576u); // alpha reader
        mov(8,r10.f(),-1e30f);mov(8,r11.f(),0.0f); // running max (exp2 units) and half-row sum
        for(int i=16;i<96;i++) mov(8,GRF(i).ud(),0u);
        for(int i=121;i<128;i++) mov(8,GRF(i).ud(),0u);
        // r120:r127 was the dummy-DPASW accumulator and is otherwise unused now, so r120
        // becomes the durable copy of the hardware local ID (nGEN backs getLocalID with
        // GRF(1), which the loop reuses as the Q base / P handoff address).
        mov(8,GRF(120).ud(),r14.ud());
    }
    void halves(bool pv,int kb,int first,int dest=112) {
        const auto address=pv ? vAddr : kAddr;
        const char *plane=pv ? "v" : "k";
        if(address!=Addr::legacy) {
            const auto offset=int16_t(pv ? (kb*4+first)*256 : kb*512);
            const auto tileBase=pv ? r7.d(1) : r7.d(5);
            if(address==Addr::fused && offset)
                add3(1,r3.d(0),r5.d(pv ? 2 : 1),tileBase,offset);
            else if(address==Addr::fused)
                add(1,r3.d(0),r5.d(pv ? 2 : 1),tileBase);
            else
                add(1,r3.d(0),tileBase,offset);
            load(1,GRF(dest),block(word,64) | (pv ? vCache : kCache),surface(plane),r3);
            return;
        }
        if(!pv) {
            add(1,r3.ud(0),r5.ud(1),uint32_t(kb*512));
            add(1,r3.ud(0),r3.ud(0),r7.ud(5));
            load(1,GRF(dest),block(word,64),surface(plane),r3);
            return;
        }
        add(1,r3.ud(0),r5.ud(2),uint32_t((kb*4+first)*256));
        add(1,r3.ud(0),r3.ud(0),earlyAddress()?r7.ud(1):r13.ud(0));
        load(1,GRF(dest),block(word,64),surface(plane),r3);
    }
    unsigned pairOffset(int j) const {
        const int g=handoff.pairsPerLane;
        return uint32_t((j/g)*64*g + (j%g)*8);
    }
    void panel(GRF base,int kb,int b,int slot,int destination=-1,bool pPanel=false) {
        int first=destination>=0 ? destination : 96+8*slot;
        if((destination<0 || pPanel) && handoff.pairsPerLane) {
            for(int j=0;j<4;j+=handoff.readPairs) {
                xor_(8,r2.ud(),base.ud(),uint32_t(kb*2048+b*256)+pairOffset(j));
                load(8,GRF(first+2*j),word(2*handoff.readPairs),shared,r2);
            }
            return;
        }
        for(int j=0;j<4;j++) {
            xor_(8,r2.ud(),base.ud(),uint32_t(kb*2048+b*256+j*64));
            load(8,GRF(first+2*j),word(2),shared,r2);
        }
    }
    int qSource(int k,int slot) const {
        return usesLowWindow() ? 96+8*slot : 184+8*k;
    }
    void getQ(int k,int slot) {
        if(qmode==QMode::q8) return;
        const int width=(qmode==QMode::copy16 || qmode==QMode::shadow16) ? 16 : 8;
        for(int j=0;j<8;j+=width/8)
            mov(width,GRF(96+8*slot+j).ud(),GRF(184+8*k+j).ud());
    }
    void primeQ() {
        // One panel block per 16-d k-group; D64 only needs the four real ones.
        for(int k=0;k<kSteps();k++) panel(r1,k,0,0,184+8*k);
    }
    void openMacro() {
        // The 12 dummy DPASWs per tile are removed; the arithmetic is unchanged.
    }
    void updateTwo(int dst0,int dst1,int aBase,int bBase,bool fromZero,bool keepOpen) {
        for(int i=0;i<2;i++) {
            GRF dst(i ? dst1 : dst0);
            InstructionModifier mod=8;
            if(i==0 || keepOpen) mod|=Atomic;
            dpasw(mod,8,8,dst.f(),fromZero ? null.f() : dst.f(),GRF(bBase).bf(),GRF(aBase+4*i).bf());
        }
    }
    void macro(int dst0,int dst1,int slot,int kBase=112,int bBase=-1,bool fromZero=false) {
        openMacro();
        updateTwo(dst0,dst1,kBase,bBase<0 ? 96+8*slot : bBase,fromZero,false);
    }
    // K0..K2 get dedicated slots across softmax and PV; K3/K4 retire before V2/V3.
    static constexpr int mappedSlots[]={112,128,144,168,176,248,104,136};
    // dst = tile mod n. The loop only visits tile < n, so the compare never fires there;
    // it makes the wrap explicit and always correct, so an accidental `tile == n` from a
    // future drain step wraps back *inside* the segment instead of reading the next
    // segment's K/V planes. n == 0 never reaches this code (`done` at entry).
    void wrapK(Subregister dst,Subregister tile) {
        mov(1,dst,tile);
        cmp(1|ge|f0[0],null.ud(),dst,r7.ud(0));
        add(1|f0[0],dst,dst,-r7.ud(0));
    }
    // dst = (tile-1) mod n, written as tile+n-1 so tile == 0 wraps to n-1 as well.
    void wrapV(Subregister dst,Subregister tile) {
        add(1,dst,tile,-1);
        add(1,dst,dst,r7.ud(0));
        cmp(1|ge|f0[0],null.ud(),dst,r7.ud(0));
        add(1|f0[0],dst,dst,-r7.ud(0));
    }
    void prepareKBase(Subregister tile) {
        wrapK(r7.ud(5),tile);
        shl(1,r7.ud(5),r7.ud(5),13);
        if(kAddr==Addr::tile || kAddr==Addr::carry)
            add(1,r7.ud(5),r7.ud(5),r5.ud(1));
        else
            add(1,r7.ud(5),r7.ud(5),0u);
    }
    void loadPrefix(Subregister tile) {
        prepareKBase(tile);
        for(int k=0;k<prefix;k++) halves(false,k,0,mappedSlots[k]);
    }
    void issueNext(NextK phase) {
        if(nextK!=phase) return;
        Label skip;
        add(1,r7.ud(4),r7.ud(3),1u);
        cmp(1|eq|f0[0],null.ud(),r7.ud(4),r7.ud(0));jmpi(1|f0[0],skip);
        loadPrefix(r7.ud(4));
        mark(skip);
    }
    // GQA causal mask for the diagonal (last) key tile. The 64-row block is
    // row = head*8 + token, so the SIMD8 lane is the token offset and each of the 16
    // S GRFs is one key of this SG's 16-key half. A key is visible when
    //   key < valid_len  and  key <= token
    // i.e. key <= min(token, valid_len-1). The first k tiles are entirely below the
    // token block and are never masked; only the last tile needs this pass.
    void gqaMask() {
        // r1 = min(block_token + lane, valid_len-1), per lane
        and_(8,r1.ud(),GRF(120).ud(),7u);
        shl(1,r2.ud(0),r7.ud(2),3);                 // wg*8
        add(8,r1.ud(),r1.ud(),r2.ud(0));            // token
        add(1,r3.ud(0),r7.ud(6),-1);                // valid_len-1
        min_(8,r1.ud(),r1.ud(),r3.ud(0));
        // r2 = tile*32 + (sg>>3)*16 = first key of this SG's half
        shr(1,r2.ud(0),r5.ud(0),3);
        shl(1,r2.ud(0),r2.ud(0),4);
        shl(1,r3.ud(0),r7.ud(3),5);
        add(1,r2.ud(0),r2.ud(0),r3.ud(0));
        for(int reg=0;reg<16;reg++) {
            if(reg) add(1,r2.ud(0),r2.ud(0),1u);
            cmp(8|gt|f0[0],null.ud(),r2.ud(0),r1.ud());
            mov(8|f0[0],GRF(80+reg).f(),-1e30f);
        }
    }
    void qk(bool steady=false) {
        if(qkInit!=QKInit::null0) {
            const int width=qkInit==QKInit::zero16 ? 16 : 8;
            for(int i=80;i<96;i+=width/8) mov(width,GRF(i).ud(),0u);
        }
        // The previous PV stage already prepared this tile for the three-load K prefix.
        if(!steady || kAddr!=Addr::carry) prepareKBase(r7.ud(3));
        if(steady && vmode==VMode::front) prefetchVTile();
        if(probe==Probe::wide) {
            for(int k=0;k<8;k+=2) {
                if(steady && vmode==VMode::striped) readV(k/2);
                halves(false,k,0);getQ(k,0);getQ(k+1,1);macro(80,88,0,112,qSource(k,0),k==0 && qkInit==QKInit::null0);
                halves(false,k+1,0);macro(80,88,1,112,qSource(k+1,1));
            }
            return;
        }
        // A K payload spans eight GRFs. Refill a slot immediately after its two useful DPASWs.
        // r96:r103 stays available for Q. r120:r127 stays reserved for dummy DPASW.
        const int regular[]={112,104,128,136,144,248};
        // K2 and K3 retire before the V2 and V3 writes at k=4 and k=6.
        const int sharedKV[]={112,104,168,176,144,248,128,136};
        const int *dests=nextK!=NextK::original ? mappedSlots : (probe==Probe::sharedSlots ? sharedKV : regular);
        // D64: only the low half of each K part is real, so QK runs 4 of the 8 k-steps
        // (k16 block = 16 d). The K slot rotation is unchanged: 3 payloads are prefetched
        // by loadPrefix(), the 4th (168) is refilled here and dies at the end of step 3.
        // The V payloads used to ride the QK loop at k = 0,2,4,6; with only 4 steps,
        // V2/V3 (168/176) would clobber K3 (168), so V0/V1 are issued up front and
        // V2/V3 right after the last K step has consumed it.
        int depth=d64 ? 4 : kDepth;
        for(int k=steady ? prefix : 0;k<depth;k++)halves(false,k,0,dests[k]);
        // D64: only SGs 0..7 own the low 64 d; the other 8 would read the zero half.
        if(steady && d64 && vmode==VMode::striped) {
            Label skipV0;
            cmp(1|ge|f0[0],null.ud(),r5.ud(0),8u);
            jmpi(1|f0[0],skipV0);
            readV(0); readV(1);
            mark(skipV0);
        }
        for(int k=0;k<kSteps();k++) {
            if(steady && !d64 && vmode==VMode::striped && k%2==0) readV(k/2);
            int slot=dests[k%depth];
            getQ(k,0);macro(80,88,0,slot,qSource(k,0),k==0 && qkInit==QKInit::null0);
            if(k+depth<kSteps())halves(false,k+depth,0,slot);
        }
        if(steady && d64 && vmode==VMode::striped) {
            Label skipV1;
            cmp(1|ge|f0[0],null.ud(),r5.ud(0),8u);
            jmpi(1|f0[0],skipV1);
            readV(2); readV(3);
            mark(skipV1);
        }
        if(gqa) {
            // The diagonal tile is the last tile of this workgroup's range.
            Label skipMask;
            add(1,r2.ud(0),r7.ud(0),-1u);
            cmp(1|ne|f1[0],null.ud(),r7.ud(3),r2.ud(0));
            jmpi(1|f1[0],skipMask);
            gqaMask();
            mark(skipMask);
        }
    }
    static constexpr float scoreScale=0.12751743f;
    void scaleScores() {
        for(int j=80;j<96;j+=alu.scoreWidth/8)
            mul(alu.scoreWidth,GRF(j).f(),GRF(j).f(),scoreScale);
    }
    void localMaxStore() {
        if(scorePlace==ScorePlace::scaled) scaleScores();
        if(maxTree==MaxTree::adjacent) {
            for(int i=0;i<8;i++)
                max_(8,GRF(96+i).f(),GRF(80+2*i).f(),GRF(81+2*i).f());
            for(int span=1;span<8;span*=2)
                for(int i=0;i<8;i+=2*span)
                    max_(8,GRF(96+i).f(),GRF(96+i).f(),GRF(96+i+span).f());
        } else {
            // Keep the eight query lanes independent. Fold 16 key GRFs into r96.
            for(int span=8;span;span/=2) {
                const int src=span==8 ? 80 : 96;
                const int regs=maxTree==MaxTree::fold16 && span>=2 ? 2 : 1;
                for(int i=0;i<span;i+=regs)
                    max_(8*regs,GRF(96+i).f(),GRF(src+i).f(),GRF(src+i+span).f());
            }
        }
        if(scorePlace!=ScorePlace::scaled) mul(8,r96.f(),r96.f(),scoreScale);
        add(8,r2.ud(),r9.ud(),r13.ud(2)); // double-buffer partial maxima as well as P and alpha
        store(8,word,shared,r2,r96);
    }
    void publishMax() {
        if(scorePlace==ScorePlace::scaled) { publish(); return; }
        if(scorePlace==ScorePlace::store) scaleScores();
        slmfence(r3);
        if(scorePlace==ScorePlace::fence) scaleScores();
        mov(8,null.ud(),r3.ud());
        barriersignal(InstructionModifier(),r2);
        if(scorePlace==ScorePlace::signal) scaleScores();
        barrierwait();
    }
    void mergeMaxAndAlpha(bool steady=false) {
        add(8,r14.ud(),r9.ud(),0u);
        {
            xor_(8,r2.ud(),r14.ud(),256u);add(8,r2.ud(),r2.ud(),r13.ud(2));
            load(8,r100,word,shared,r2);
            if(steady && firstP==FirstP::peer) readPPair(0,r15);
            if(steady && firstP==FirstP::split) readP(0,1,r15);
            max_(8,r96.f(),r96.f(),r100.f());
            max_(8,r96.f(),r96.f(),r10.f());
        }
        add(8,r98.f(),r10.f(),-r96.f());exp(8,r98.f(),r98.f());
        if(steady && firstP==FirstP::alpha) readPPair(0,r15);
        mov(8,r10.f(),r96.f());mul(8,r11.f(),r11.f(),r98.f());
        add(8,r2.ud(),r14.ud(),-2048);add(8,r2.ud(),r2.ud(),r13.ud(2));
        store(8,word,shared,r2,r98);
    }
    void expAndSum(GRF center,bool withPV=false) {
        constexpr int expGroup=8,sumChains=2;
        // The paired schedules use two dead GRFs outside PV's r96:r119 operand window.
        auto partial=[&](int index) { return GRF(withPV?(index?15:4):(99+index)); };
        const bool packed=alu.prob!=Prob::original && alu.prob!=Prob::pair8;
        const bool wideSub=alu.prob==Prob::sub16 || alu.prob==Prob::both16;
        const bool wideExp=alu.prob==Prob::exp16 || alu.prob==Prob::both16;
        if(packed) {
            mov(8,r248.f(),center.f());
            mov(8,r249.f(),center.f());
        }
        // The next K prefix occupies r112, r128 and r144; alpha starts at r252.
        GRF chainPair(withPV ? 250 : 100);
        if(!packedSum) mov(8,partial(0).f(),0.0f);
        for(int base=0;base<16;base+=expGroup) {
            const int block=base/expGroup;
            if(withPV && (pIssue==PIssue::expGroup ||
                    (block==0 && pIssue==PIssue::beforeSum))) readPPair(block);
            for(int i=base;i<base+expGroup;i+=2) {
                GRF lo(80+i),hi(81+i);
                if(alu.prob==Prob::original) {
                    add(8,lo.f(),lo.f(),-center.f()); exp(8,lo.f(),lo.f());
                    add(8,hi.f(),hi.f(),-center.f()); exp(8,hi.f(),hi.f());
                } else {
                    if(wideSub) add(16,lo.f(),lo.f(),-r248.f());
                    else {
                        add(8,lo.f(),lo.f(),packed ? -r248.f() : -center.f());
                        add(8,hi.f(),hi.f(),packed ? -r249.f() : -center.f());
                    }
                    if(wideExp) exp(16,lo.f(),lo.f());
                    else { exp(8,lo.f(),lo.f()); exp(8,hi.f(),hi.f()); }
                }
                if(withPV && block==0) afterFirstBlockExp(i/2);
                if(withPV && block==1 && lowPack==LowPack::spread)
                    packDirectPair((i-8)/2,152);
            }
            if(withPV) {
                if(block==0 && thirdP==ThirdP::beforePV) readP(1,0,r14);
                if(block==1 && highPack==HighPack::front) packHalf(1);
                pvBlock(block,true);
                if(block==0 && (pIssue==PIssue::beforeSum || pIssue==PIssue::afterK ||
                                pIssue==PIssue::beforeK)) {
                    if(thirdP==ThirdP::normal) readPPair(1);
                    else readP(1,1,r14);
                }
            }
            if(withPV && block==0 && lowPack==LowPack::gap) packHalf(0);
            if(packedSum) {
                // The two SIMD8 halves track the original even and odd chains.
                for(int i=(block==0 ? 2 : base);i<base+expGroup;i+=2)
                    add(16,chainPair.f(),i==2 ? r80.f() : chainPair.f(),GRF(80+i).f());
                continue;
            }
            for(int i=base;i<base+expGroup;i++) {
                int chain=i%sumChains;
                // The first term of each extra chain stays in its live probability GRF.
                // Read that GRF when adding the second term to avoid an extra move.
                if(chain!=0 && i<sumChains) continue;
                GRF acc=partial(chain);
                GRF lhs=chain!=0 && i<2*sumChains ? GRF(80+chain) : acc;
                add(8,acc.f(),lhs.f(),GRF(80+i).f());
            }
        }
        if(packedSum) {
            add(8,partial(0).f(),chainPair.f(),GRF(withPV ? 251 : 101).f());
            return;
        }
        for(int span=1;span<sumChains;span*=2)
            for(int i=0;i<sumChains;i+=2*span)
                add(8,partial(i).f(),partial(i).f(),partial(i+span).f());
    }
    void formP() {
        mergeMaxAndAlpha();expAndSum(r10);
        add(8,r11.f(),r11.f(),r99.f());
    }
    // Shared by the attention and device conversion-test kernels.
    // Four FP32 GRFs become two GRFs of crosspacked BF16.
    void packDirectPair(int pair, int base) {
        GRF out(base+pair);
        mov(8,out.bf(0)(2),GRF(80+2*pair).f());
        mov(8,out.bf(1)(2),GRF(81+2*pair).f());
    }
    void packHalf(int half) {
        // The first K16 has finished using the striped V payload in r152:r159.
        for(int pair=4*half;pair<4*half+4;pair++) packDirectPair(pair,152);
    }
    void packPGroup(int j, int dest) {
        if(rounding==RoundP::bfdirect) {
            for(int h=0;h<2;h++) {
                packDirectPair(2*j+h,dest-2*j);
            }
            return;
        }
        for(int h=0;h<4;h+=2) {
            GRF src(80+4*j+h),tmp(100+h);
            if(rounding==RoundP::bfstage) {
                mov(16,tmp.bf(1)(2),src.f());
            } else {
                if(rounding==RoundP::wordbit) {
                    and_(16,tmp.ud(),src.uw(1)(2),uint16_t(1));
                } else {
                    shr(16,tmp.ud(),src.ud(),16);
                    and_(16,tmp.ud(),tmp.ud(),1u);
                }
                add3(16,tmp.d(),src.d(),tmp.d(),int16_t(0x7fff));
            }
        }
        for(int h=0;h<2;h++) {
            GRF lo(100+2*h),hi(101+2*h),out(dest+h);
            mov(8,out.uw(0)(2),lo.uw(1)(2));
            mov(8,out.uw(1)(2),hi.uw(1)(2));
        }
    }
    void storeP(bool steady=false) {
        add(8,r14.ud(),r8.ud(),r13.ud(1));
        if(steady && lowPack!=LowPack::original) {
            if(lowPack==LowPack::tail) packHalf(0);
            if(highPack==HighPack::tail) packHalf(1);
            xor_(8,r2.ud(),r14.ud(),pairOffset(0));
            store(8,word(8),shared,r2,r152);
            return;
        }
        for(int j=0;j<4;j++) {
            packPGroup(j,handoff.pairsPerLane ? 104+2*j : 96);
            if(!handoff.pairsPerLane) {
                xor_(8,r2.ud(),r14.ud(),uint32_t(64*j));store(8,word(2),shared,r2,r96);
            }
        }
        if(handoff.pairsPerLane) {
            for(int j=0;j<4;j+=handoff.writePairs) {
                xor_(8,r2.ud(),r14.ud(),pairOffset(j));
                store(8,word(2*handoff.writePairs),shared,r2,GRF(104+2*j));
            }
        }
    }
    void readOldAlpha() {
        add(8,r2.ud(),r12.ud(),r13.ud(2));load(8,r252,word,shared,r2);
        add(8,r2.ud(),r2.ud(),32u);load(8,r254,word,shared,r2);
    }
    void mirrorAlpha() {
        mov(8,r253.f(),r252.f());mov(8,r255.f(),r254.f());
    }
    void scalePair(int i) {
        GRF out(16+i),alpha(252+((i&8) ? 2 : 0));
        mul(16,out.f(),out.f(),alpha.f());
    }
    void scaleMacro(int m, bool issueP2AtHalf=false) {
        // Two eight-GRF accumulator blocks are updated in each PV macro.
        const int offset=(m/2)*32+(m%2)*8;
        for(int half=0;half<2;half++) {
            for(int j=0;j<8;j+=2)scalePair(offset+16*half+j);
            if(issueP2AtHalf && half==0) readP(1,0,r14);
        }
    }
    void startSteadyScale() {
        if(os.load==AlphaLoad::original) { rescale();return; }
        if(os.load==AlphaLoad::late) readOldAlpha();
        if(!os.lazy) mirrorAlpha();
        if(os.order==OOrder::linear)
            for(int i=0;i<64;i+=2)scalePair(i);
        if(os.order==OOrder::grouped)
            for(int m=0;m<4;m++)scaleMacro(m);
        if(os.order==OOrder::half || os.order==OOrder::lead)scaleMacro(0);
        if(os.order==OOrder::half)scaleMacro(1);
    }
    void scaleBeforeMacro(bool steady,int k,int m) {
        if(!steady || k!=0 || os.load==AlphaLoad::original)return;
        if(m==0 && os.lazy)mirrorAlpha();
        if(os.order==OOrder::postExp && m==0)
            for(int i=0;i<4;i++)scaleMacro(i);
        if((os.order==OOrder::expHalf && m==0) ||
           ((os.order==OOrder::expHalf || os.order==OOrder::half) && m==2)) {
            scaleMacro(m);scaleMacro(m+1);
        }
        if(os.order==OOrder::justInTime)
            scaleMacro(m, m==0 && thirdP==ThirdP::midScaleM0);
        if(os.order==OOrder::lead && m<3)scaleMacro(m+1);
    }
    void rescale() {
        if(alu.oWidth) {
            add(8,r2.ud(),r12.ud(),r13.ud(2));load(8,r248,word,shared,r2);
            add(8,r2.ud(),r2.ud(),32u);load(8,r250,word,shared,r2);
            mov(8,r249.f(),r248.f());mov(8,r251.f(),r250.f());
            for(int i=0;i<64;i+=alu.oWidth/8) {
                GRF out(16+i),alpha(248+((i&8)?2:0)+(i&1));
                mul(alu.oWidth,out.f(),out.f(),alpha.f());
            }
            return;
        }
        GRF alpha1(15);
        add(8,r2.ud(),r12.ud(),r13.ud(2));load(8,r14,word,shared,r2);
        add(8,r2.ud(),r2.ud(),32u);load(8,alpha1,word,shared,r2);
        for(int i=0;i<64;i++)mul(8,GRF(16+i).f(),GRF(16+i).f(),(i&8)?alpha1.f():r14.f());
    }
    int vSlot(int k,int half) const {
        constexpr int slots[]={112,128,136,144};
        int i=2*k+half;
        return (vmode==VMode::slots || vmode==VMode::tile) ? slots[i] : 152+8*i;
    }
    void readV(int i) {
        halves(true,i/2,2*(i%2),vSlot(i/2,i%2));
    }
    void prefetchVTile() {
        for(int i=0;i<4;i++) readV(i);
    }
    void prepareVOffset() {
        if(!earlyAddress()) return;
        wrapV(r7.ud(1),r7.ud(3));
        shl(1,r7.ud(1),r7.ud(1),13);
        if(vAddr==Addr::tile) add(1,r7.ud(1),r7.ud(1),r5.ud(2));
    }
    void readP(int k,int half,GRF address) {
        const bool relocate=k==0 && half==0 && firstP!=FirstP::stock;
        panel(address,k,half,half,relocate ? 136 : -1,true);
    }
    void readPPair(int k,GRF address=GRF(14)) {
        readP(k,0,address);readP(k,1,address);
    }
    bool earlyPanelScale() const {
        return panelTiming==PanelTiming::mid || panelTiming==PanelTiming::spread || panelTiming==PanelTiming::midPV;
    }
    void scaleBlockSlice(int panel,int block,int begin,int end) {
        for(int i=begin;i<end;i++) scalePair(16*block+8*panel+2*i);
    }
    void updatePanel(int k,int panelIndex) {
        const bool joined=grouping==PVGrouping::quad || (k==0 && grouping==PVGrouping::quad0)
                                                 || (k==1 && grouping==PVGrouping::quad1);
        const bool splitScale=grouping==PVGrouping::order || (k==0 && panelTiming==PanelTiming::splitJIT);
        const bool alreadyScaled=k==0 && panelIndex==0 && earlyPanelScale();
        const int prob=panelIndex ? 104 : (k==0 ? 136 : 96);
        const int dst=16+8*panelIndex;
        if(k==0 && panelIndex==1 && secondScale.perBlock>0) {
            for(int b=0;b<4;b++) scaleBlockSlice(1,b,secondScale.perBlock,4);
        } else if(k==0 && panelIndex==0 && secondScale.capFirst) {
            for(int b=0;b<4;b++) scaleBlockSlice(0,b,2,4);
        } else if(!alreadyScaled) {
            scaleBeforeMacro(true,k,panelIndex);
            if(!splitScale) scaleBeforeMacro(true,k,panelIndex+2);
        }
        openMacro();
        updateTwo(dst,dst+16,vSlot(k,0),prob,false,joined);
        if(splitScale) scaleBeforeMacro(true,k,panelIndex+2);
        if(!joined) openMacro();
        updateTwo(dst+32,dst+48,vSlot(k,1),prob,false,false);
    }
    void afterFirstBlockExp(int expIndex) {
        if(panelTiming==PanelTiming::spread) {
            scaleBlockSlice(0,expIndex,0,secondScale.capFirst ? 2 : 4);
            if(secondScale.bulk) {
                if(expIndex==3)
                    for(int b=0;b<4;b++) scaleBlockSlice(1,b,0,secondScale.perBlock);
            } else {
                scaleBlockSlice(1,expIndex,0,secondScale.perBlock);
            }
        } else if(expIndex==1 && (panelTiming==PanelTiming::mid || panelTiming==PanelTiming::midPV)) {
            scaleMacro(0);
            scaleMacro(2);
            if(panelTiming==PanelTiming::midPV) updatePanel(0,0);
        }
    }
    void pvByPanel(int k) {
        if(k!=0 || panelTiming!=PanelTiming::midPV) updatePanel(k,0);
        if(k==1 && highPack==HighPack::mid) packHalf(1);
        updatePanel(k,1);
    }
    void pvBlock(int k,bool steady=false) {
        // D64: the SG's O accumulator covers 32 d, and only the SGs whose d-chunk is
        // below 64 (sg/4 < 2, i.e. sg 0..7) produce non-zero output. The other 8 SGs
        // would multiply the all-zero upper half of V, so they skip the whole PV body.
        // There is no barrier inside pvBody, so a per-SG branch is safe.
        if(d64) {
            Label skip;
            cmp(1|ge|f0[0],null.ud(),r5.ud(0),8u);
            jmpi(1|f0[0],skip);
            pvBody(k,steady);
            mark(skip);
            return;
        }
        pvBody(k,steady);
    }
    void pvBody(int k,bool steady) {
        if(steady && grouping!=PVGrouping::native) { pvByPanel(k); return; }
        int lo=vSlot(k,0), hi=vSlot(k,1);
        if(vmode==VMode::slots) readV(2*k);
        const bool staged=steady && pIssue!=PIssue::direct && pIssue!=PIssue::addr;
        if(staged && pIssue==PIssue::burst) readPPair(k);
        if(!staged) panel(r14,k,0,0);
        const int head=steady && k==0 && firstP!=FirstP::stock ? 136 : -1;
        scaleBeforeMacro(steady,k,0);
        if(steady && k==0 && thirdP==ThirdP::afterScaleM0) readP(1,0,r14);
        macro(16,32,0,lo,head);
        if(steady && k==0 && thirdP==ThirdP::afterM0) readP(1,0,r14);
        if(!staged) panel(r14,k,1,1);
        scaleBeforeMacro(steady,k,1);macro(24,40,1,lo);
        if(steady && k==0 && thirdP==ThirdP::afterM1) readP(1,0,r14);
        if(vmode==VMode::slots) readV(2*k+1);
        scaleBeforeMacro(steady,k,2);macro(48,64,0,hi,head);
        if(steady && k==0 && thirdP==ThirdP::afterM2) readP(1,0,r14);
        scaleBeforeMacro(steady,k,3);
        if(steady && k==0 && thirdP==ThirdP::afterScaleM3) readP(1,0,r14);
        macro(56,72,1,hi);
    }
    void pv() {
        add(8,r14.ud(),r6.ud(),r13.ud(1));
        for(int k=0;k<2;k++)pvBlock(k);
    }
    // Per-lane byte offsets come from localID: sg = localID/8 (already r5.0) and
    // lane = localID%8. r2 ends up holding (localID&7)<<shift.
    // r1 and r14 are both reused as scratch inside the loop, so the lane index is read
    // back from the hardware local ID here instead of being cached at entry.
    void laneOffset(unsigned shift) {
        and_(8,r2.ud(),GRF(120).ud(),7u);
        if(shift) shl(8,r2.ud(),r2.ud(),shift);
    }
    // O fp32 checkpoint between segments: [wg][sg][block of 8 regs][lane][8 dwords],
    // 2048 B per SG, 16 MiB per head. This is the only large intermediate buffer; it is
    // shared by every head (the launcher reuses one allocation).
    void checkpoint(bool restore) {
        mul(1,r3.ud(0),r7.ud(2),16u);
        add(1,r3.ud(0),r3.ud(0),r5.ud(0));
        mul(1,r3.ud(0),r3.ud(0),2048u);
        laneOffset(5);
        add(8,r2.ud(),r2.ud(),r3.ud(0));
        for(int i=0;i<64;i+=8) {
            const auto spec=word(8) | checkpointCache;
            if(restore) load(8,GRF(16+i),spec,surface("state"),r2);
            else store(8,spec,surface("state"),r2,GRF(16+i));
            if(i+8<64) add(8,r2.ud(),r2.ud(),256u);
        }
        // m and the half-row denominator: [wg][sg][lane][max, l], 64 B per SG (512 KiB
        // per head). Kept out of the O buffer so the last segment never touches it.
        mul(1,r3.ud(0),r7.ud(2),16u);
        add(1,r3.ud(0),r3.ud(0),r5.ud(0));
        mul(1,r3.ud(0),r3.ud(0),64u);
        laneOffset(3);
        add(8,r2.ud(),r2.ud(),r3.ud(0));
        const auto stats=word(2) | checkpointCache;
        if(restore) load(8,r10,stats,surface("ml"),r2);
        else store(8,stats,surface("ml"),r2,r10);
    }
    // Single source for the [token] ABI shared by the O epilogue, the den export and the
    // split-reduce contract:
    //   token = wg*64 + (sg%4)*16 + e*8 + lane,  d = (sg/4)*32 + b*8 + g
    // The caller adds the per-message (b,e) term from oMessage()/denMessage(); this folds
    // the wg/sg/lane part into r2 (per-lane byte offset) plus the d chunk for `o`.
    //   den: fp32[blocks*64], one value per token   -> byte = token*4
    //   o:   bf16[token][d]                          -> byte = token*256 + d*2
    static int oMessage(int b,int e) { return b*16+e*2048; }
    static int denMessage(int e) { return e*32; }
    void tokenAddr(bool forDen) {
        if(forDen) {
            mul(1,r3.ud(0),r7.ud(2),256u);              // wg*64 tokens * 4 B
            and_(1,r4.ud(0),r5.ud(0),3u);               // sg%4
            mul(1,r4.ud(0),r4.ud(0),64u);               // *16 tokens * 4 B
            add(1,r3.ud(0),r3.ud(0),r4.ud(0));
            laneOffset(2);                              // lane*4
        } else {
            mul(1,r3.ud(0),r7.ud(2),16384u);            // wg*64 tokens * 256 B
            and_(1,r4.ud(0),r5.ud(0),3u);               // sg%4
            mul(1,r4.ud(0),r4.ud(0),4096u);             // *16 tokens * 256 B
            add(1,r3.ud(0),r3.ud(0),r4.ud(0));
            shr(1,r4.ud(0),r5.ud(0),2);                 // sg/4: d chunk of 32
            mul(1,r4.ud(0),r4.ud(0),64u);               // *32 d * 2 B
            add(1,r3.ud(0),r3.ud(0),r4.ud(0));
            laneOffset(8);                              // lane*256
        }
        add(8,r2.ud(),r2.ud(),r3.ud(0));
    }
    // The denominator `finish()` normalizes with, computed in exactly one place: each
    // token's l is the sum of the two rows written by its two score-owner SGs
    // (sg = 2*(sg%4)+e and that +8). Raw values (no max(1,.) and no reciprocal) for the
    // e=0 token block land in r96, for e=1 in r104; r88 is a reused row temporary.
    // r9 (l slot), r11 (l) and r12 (row base) are set up in init() and untouched by the
    // loop and by checkpoint(), so this works at the end of first/middle as well.
    void denominator() {
        store(8,word,shared,r9,r11);
        publish();
        for(int tok=0;tok<2;tok++) {
            add(8,r2.ud(),r12.ud(),uint32_t(2048+32*tok));
            load(8,GRF(96+8*tok),word,shared,r2);
            add(8,r2.ud(),r2.ud(),256u);
            load(8,GRF(88),word,shared,r2);
            add(8,GRF(96+8*tok).f(),GRF(96+8*tok).f(),GRF(88).f());
        }
    }
    // Split-attention ABI: publish the partial denominator next to the O/m/l checkpoint.
    // `first` is the variant the split scheme dispatches for every slot; `middle` keeps
    // the same export so both partial exits are uniform.
    void exportDenominator() {
        denominator();
        tokenAddr(true);
        for(int e=0;e<2;e++) {
            if(e) add(8,r2.ud(),r2.ud(),uint32_t(denMessage(e)-denMessage(e-1)));
            store(8,word,surface("den"),r2,GRF(96+8*e));
        }
    }
    void finish() {
        // Normalize with the raw denominator from denominator(): max(1,.) then reciprocal,
        // applied to the O register blocks whose token block is e == tok.
        denominator();
        for(int tok=0;tok<2;tok++) {
            GRF den(96+8*tok);
            max_(8,den.f(),den.f(),1.0f);inv(8,den.f(),den.f());
            for(int i=0;i<64;i++) if(((i/8)%2)==tok) mul(8,GRF(16+i).f(),GRF(16+i).f(),den.f());
        }
        // bf16 O, written straight into the [token][d] plane of this head:
        //   token = wg*64 + (sg%4)*16 + e*8 + lane, d = (sg/4)*32 + b*8 + g.
        // Eight fp32 registers (g=0..7) become four dwords (16 B) per lane, so one
        // 128-byte message per (b,e) replaces eight 32-byte fp32 stores.
        tokenAddr(false);
        int cur=0;
        for(int b=0;b<4;b++) {
            for(int e=0;e<2;e++) {
                const int base=16+(b*2+e)*8;
                for(int p=0;p<4;p++) {
                    mov(8,GRF(104+p).bf(0)(2),GRF(base+2*p).f());
                    mov(8,GRF(104+p).bf(1)(2),GRF(base+2*p+1).f());
                }
                const int target=oMessage(b,e);
                if(target!=cur) { add(8,r2.ud(),r2.ud(),int16_t(target-cur)); cur=target; }
                store(8,word(4),surface("o"),r2,r104);
            }
        }
        epilogue();
    }
    void epoch(bool previous=false) {
        and_(1,r13.ud(3),r7.ud(3),1u);
        if(previous)xor_(1,r13.ud(3),r13.ud(3),1u);
        if(previous && !earlyAddress()) {
            // In the loop and the drain, PV consumes tile t-1; P and alpha keep their parity.
            wrapV(r13.ud(0),r7.ud(3));
            shl(1,r13.ud(0),r13.ud(0),13);
        } else if(!previous) {
            shl(1,r13.ud(0),r13.ud(3),13);
        }
        shl(1,r13.ud(1),r13.ud(3),12);add(1,r13.ud(1),r13.ud(1),16384u);
        shl(1,r13.ud(2),r13.ud(3),9);
    }
public:
    explicit Fused(RoundP mode):ELFCodeGenerator(Product{genericProductFamily(HW::XeHPG),0,PlatformType::Unknown}),rounding(mode) {
        externalName("pack_test");requireSIMD(8);requireGRF(256);requireWorkgroup(8,1,1);requireLocalID(1);
        newArgument("src",ExternalArgumentType::GlobalPtr,GlobalAccessType::Surface);
        newArgument("out",ExternalArgumentType::GlobalPtr,GlobalAccessType::Surface);
        finalizeInterface();setDefaultNoMask();setDefaultAutoSWSB();prologue();
        mov(8,r12.ud(),getLocalID(0).uw(0)(1));shl(8,r12.ud(),r12.ud(),2);
        mov(1,r7.ud(0),getGroupID(0));
        shl(1,r3.ud(0),r7.ud(0),7);add(8,r2.ud(),r12.ud(),r3.ud(0));
        for(int i=0;i<4;i++) {
            load(8,GRF(80+i),word,surface("src"),r2);
            if(i<3)add(8,r2.ud(),r2.ud(),32u);
        }
        packPGroup(0,104);
        shl(1,r3.ud(0),r7.ud(0),6);add(8,r2.ud(),r12.ud(),r3.ud(0));
        store(8,word,surface("out"),r2,r104);
        add(8,r2.ud(),r2.ud(),32u);store(8,word,surface("out"),r2,r105);
        epilogue();
    }
    Fused(Probe p,VMode mode,QMode q,int depth,Segment part,int width,NextK schedule,int ahead,const Alu& opts,const Handoff& hand, PIssue issue,FirstP first,ThirdP third,OScale scale,RoundP modeP,QKInit initMode,bool sum16,MaxTree tree,ScorePlace place,PVGrouping pvGrouping,PanelTiming timing,SecondScale second,LowPack low,HighPack high,Addr km,Addr vm,CacheSettingsLSC cache,CacheSettingsLSC kHint,CacheSettingsLSC vHint,bool dh64=false,bool gqa_=false):ELFCodeGenerator(Product{genericProductFamily(HW::XeHPG),0,PlatformType::Unknown}),rounding(modeP),kAddr(km),vAddr(vm),kCache(kHint),vCache(vHint),checkpointCache(cache),lowPack(low),highPack(high),secondScale(second),panelTiming(timing),grouping(pvGrouping),maxTree(tree),scorePlace(place),qkInit(initMode),packedSum(sum16),alu(opts),os(scale),handoff(hand),pIssue(issue),firstP(first),thirdP(third),probe(p),vmode(mode),qmode(q),kDepth(depth),segment(part),stateWidth(width),nextK(schedule),prefix(ahead),d64(dh64),gqa(gqa_) {
        if((km!=Addr::legacy || vm!=Addr::legacy) &&
                (mode!=VMode::striped || schedule!=NextK::beforePV || ahead!=3 || vm==Addr::carry))
            throw std::runtime_error("KV address variants require the striped V and three-load K prefix");
        if((low!=LowPack::original || high!=HighPack::tail) &&
           (low==LowPack::original || modeP!=RoundP::bfdirect || pvGrouping!=PVGrouping::quad ||
            mode!=VMode::striped || timing!=PanelTiming::spread || hand.writePairs!=4))
            throw std::runtime_error("Packed probability staging needs wide SLM and dead first-K16 V registers");
        if(secondScale.perBlock>0 && (panelTiming!=PanelTiming::spread ||
               (grouping!=PVGrouping::quad && grouping!=PVGrouping::quad1)))
            throw std::runtime_error("Second-panel scaling requires spread and a register-resident panel");
        if(panelTiming!=PanelTiming::late && ((grouping!=PVGrouping::quad && grouping!=PVGrouping::quad1)
           || opts.prob!=Prob::both16 || (panelTiming==PanelTiming::splitJIT && grouping!=PVGrouping::quad1)))
            throw std::runtime_error("Panel timing requires paired SIMD16 exp and the selected PV macro lengths");
        if(grouping!=PVGrouping::native &&
           (mode!=VMode::striped || issue!=PIssue::beforeK || first!=FirstP::peer || third!=ThirdP::normal
            || scale.order!=OOrder::justInTime || !hand.pairsPerLane))
            throw std::runtime_error("PV panel grouping requires both P panels and both V halves in registers");
        externalName("joint");requireSIMD(8);requireGRF(256);requireDPAS();requireBarrier();
        requireSLM(28672);requireWorkgroup(128,1,1);requireWalkOrder(0,1,2);requireLocalID(1);
        // Production ABI: two Q/K/V planes (K and V are per-head, 8 MiB each), one bf16
        // output plane, one fp32 O checkpoint plane, one m/l checkpoint plane and one
        // fp32 denominator plane (raw per-token softmax denominator, written by the split
        // partials; see denominator()/tokenAddr()).
        for(auto n:{"q","k","v","o","state","ml","den"})newArgument(n,ExternalArgumentType::GlobalPtr,GlobalAccessType::Surface);
        newArgument<uint32_t>("iters");newArgument<uint32_t>("phasecode"); // n | (first tile << 16); phasecode retired (kept for ABI)
        finalizeInterface();setDefaultNoMask();setDefaultAutoSWSB();init();
        if(segment==Segment::middle || segment==Segment::last) checkpoint(true);
        Label loop,done,drain;
        cmp(1|eq|f0[0],null.ud(),r7.ud(0),0u);jmpi(1|f0[0],done);
        primeQ();epoch();qk();localMaxStore();publishMax();formP();storeP();
        mov(1,r7.ud(3),1u);
        cmp(1|eq|f0[0],null.ud(),r7.ud(0),1u);jmpi(1|f0[0],drain);
        if(prefix) loadPrefix(r7.ud(3));
        mark(loop);
        epoch();prepareVOffset();qk(true);localMaxStore();
        issueNext(NextK::beforeBarrier);
        if(preparedP()) {
            xor_(1,r13.ud(4),r13.ud(1),4096u);
            add(8,r15.ud(),r6.ud(),r13.ud(4));
        }
        publishMax();
        if(firstP==FirstP::published) readPPair(0,r15);
        if(firstP==FirstP::split) readP(0,0,r15);
        mergeMaxAndAlpha(true);epoch(true);
        if(preparedP()) mov(8,r14.ud(),r15.ud());
        else if(pIssue!=PIssue::direct) add(8,r14.ud(),r6.ud(),r13.ud(1));
        if(pIssue==PIssue::beforeK && (!preparedP() || firstP==FirstP::prepared)) readPPair(0);
        if(os.load==AlphaLoad::preP)readOldAlpha();
        if(thirdP==ThirdP::beforeK) readP(1,0,r14);
        if(os.load==AlphaLoad::postP)readOldAlpha();
        issueNext(NextK::beforePV);
        if(thirdP==ThirdP::afterK) readP(1,0,r14);
        if(pIssue==PIssue::afterK) readPPair(0);
        if(vmode==VMode::tile) prefetchVTile();
        startSteadyScale();
        if(pIssue==PIssue::direct) add(8,r14.ud(),r6.ud(),r13.ud(1));
        expAndSum(r10,true);
        add(8,r11.f(),r11.f(),r4.f());epoch();storeP(true);issueNext(NextK::tail);
        add(1,r7.ud(3),r7.ud(3),1u);
        cmp(1|lt|f0[0],null.ud(),r7.ud(3),r7.ud(0));jmpi(1|f0[0],loop);
        mark(drain);publish();prepareVOffset();epoch(true);
        if(vmode!=VMode::slots) prefetchVTile();
        rescale();pv();
        mark(done);
        if(segment==Segment::first || segment==Segment::middle) {
            checkpoint(false);
            exportDenominator();
            epilogue();
        } else finish();
    }
};
int main(int argc,char** argv) {
    fs::path out="out";
    bool d64=false;
    bool gqa=false;
    bool haveOut=false;
    for(int i=1;i<argc;i++) {
        std::string a=argv[i];
        if(a=="--d64") d64=true;
        else if(a=="--gqa") gqa=true;
        else if(a=="--help" || a=="-h") {
            std::fprintf(stderr,"usage: %s [out-dir] [--d64|--gqa]\n",argv[0]);
            return 0;
        }
        else if(!haveOut) { out=a; haveOut=true; }
        else {
            std::fprintf(stderr,"usage: %s [out-dir] [--d64|--gqa]\n",argv[0]);
            return 1;
        }
    }
    if (gqa && d64) {
        std::fprintf(stderr, "--gqa and --d64 are separate configurations\n");
        return 1;
    }
    fs::create_directories(out);
    // The release emits one production configuration per head dimension: bf16 D=128 by
    // default, or the padded-D128 D=64 mode with --d64. `--gqa` emits the 8-token x
    // 8-head-slot GQA causal kernel instead (one group plane per local KV group).
    const Addr km=Addr::fused,vm=Addr::fused;
    const Alu wide={"all16",16,16,Prob::both16};
    const Handoff hand={"g8rw",4,4,4,false};
    struct Role { const char *name; Segment segment; int width; };
    const Role roles[]={{"whole",Segment::whole,1},{"first",Segment::first,8},
                        {"middle",Segment::middle,8},{"last",Segment::last,8}};
    auto emit=[&](const std::string& name,const Role& role,CacheSettingsLSC cache,bool gqaMode) {
        Fused gen(Probe::sharedSlots,VMode::striped,QMode::q8,8,role.segment,role.width,
                  NextK::beforePV,3,wide,hand,PIssue::beforeK,FirstP::peer,ThirdP::normal,
                  OScale{AlphaLoad::postP,OOrder::justInTime,false},RoundP::bfdirect,
                  QKInit::null0,false,MaxTree::fold16,ScorePlace::signal,PVGrouping::quad,
                  PanelTiming::spread,SecondScale{4},LowPack::original,HighPack::tail,
                  km,vm,cache,CacheSettingsLSC::Default,CacheSettingsLSC::Default,d64,gqaMode);
        auto bytes=gen.getBinary();
        std::ofstream f(out/(name+".bin"),std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    };
    if(gqa) {
        // One dispatch per local KV group: grid = ceil(valid_len/8) workgroups. Each
        // workgroup owns 8 query tokens x up to 8 Q-head slots and spends its last key
        // tile on the causally masked diagonal. The 9-argument ABI is kept; `phasecode`
        // carries valid_len and `iters` is ignored.
        emit("gqa_whole_def",roles[0],CacheSettingsLSC::Default,true);
        return 0;
    }
    for(const auto& role:roles) {
        emit(std::string("prod_")+role.name+"_def",role,CacheSettingsLSC::Default,false);
        if(role.segment!=Segment::whole)
            emit(std::string("prod_")+role.name+"_uc",role,CacheSettingsLSC::L1UC_L3UC,false);
    }
    return 0;
}
