#!/usr/bin/env python3
"""Task 3H, SKY130HD: checksum-verified functional preflight and one-lane
OpenROAD floorplan/placement of the *exact mapped netlist* from Task 3G.

No routing, DRC, LVS, tape-out, full Qwen inference, or achieved fmax is claimed.
This program attempts to install an official OpenROAD prebuilt package if
none is available, packages logs on *all* code paths, and downloads a ZIP in Colab.
"""
from __future__ import annotations
import ast,base64,csv,hashlib,io,json,os,re,shutil,subprocess,sys,traceback,urllib.request,zipfile
from pathlib import Path

NAME='Qwen35_Task3H_R3_SKY130_Placement_Results.zip'
BASE=Path('/content') if Path('/content').is_dir() else Path.cwd()
WORK=BASE/'Qwen35_Task3H_R3_SKY130_Work'
RESULTS=WORK/'results'; SRC=WORK/'source'; TEST=WORK/'verification'; CACHE=BASE/'Qwen35_Task3H_OpenROAD_Cache'
ORFS=CACHE/'OpenROAD-flow-scripts'
TECH='sky130hd'
LIB_URL='https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib'
LIB_SHA='ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9'
CORPUS_SHA='d5157db7bc82f83b78f2b3c9be199930df936601d9d6bcda35bfc2bda08bd004'
CORPUS_B85='P)h>@6aWAK2mshrh+V-E@SkuA002NA000#L004AiUvyz}YcgtIa%Ev;Vqs%zE^~IZ8EaG9Nb)<sVjyHA8wD(59*d)731+uAgCPMfcSTV;Aq}?HvLs8geQc8b?bp*YBaLLqz=xv>&#PZE-P6<E`cLXjXyVvDB}S0!7*Vn|3EdeC(+4ZHlX2U#l93%#*Ls*G-L=S$?Fmh3OuQhaLuju~t&_{!!HwDJuK6KQLXd2^Z(SV!%QW`&fpvL%V;(|#Hn_UIxi;H6tXS8lUtp5;dS@2^*IkS0kU0L>Y;|paVLv70%^r^bh9ABfC#e;fE!~;8*4*|z7y1k84M(ZvB^Ge*05U?}8Aq*q!r;OvpTo(q<<nr8j<V?kHk;5Xn+Jj;YP*)}O>(q71`yNf%nnj(GV@a}@;w?`Q)3_CU9o_NX-y9$9voXHB<n9?FQpmLT}G2lr*=G~X^9zIuw6GU%7|24JGI&L!iy=+#31hza-eY>#@LIIu>iW;H6(V-uyfoe-3<eZ$BDQS0pWccPCJZ>L~JMZ=G1bY9G@oo#C9wvoCT?FI}VLfFc#cpl8>2mU_R3Y4R-gWMR}o>h7ozAZKIWF_}kF8(Nr}2#Su3cO?Ddk8iBuUVLqB@0aTcgCR&&|KOUT3Ytlv=4dTvHqHQ-D>VeuI-s4^CNHS=mAn%QPeUYtzEZMY*I~5Q@h^Ao8kjJ%4DuJj13R*^B{u}|WjA2=Pl$H^g4p$JbT3Z&68#VoJL><s0fVcPd?{&xbqVi-xCV3mGVGf&nM*BUtB<s=hDI7F5L*7hzGv-aio4HsMFmv86Q{;>hMoNJLl$oPs&PgBWJ^kXcciPc|h3@IYnH{@&I7_2hn&?yT1bP~#wr}|%c!Nb4Gb5JRUr&#F7DLwME~S}Ehy-qR%5RBI16TBr77X=2!v_mNbcV;fIWhuUPKvi*xWeDGC`_n3q|75Wi1$b|bcT%_ntU+x!IsfoTVrmVz=lx%F5Vq4fU)pCE=^K(R`O?#rvQ!i03KyV`Sb%FdI9#>-)~v~Xi~IpHqT_t{1aI>O=7%zFdAg@5qyxZ8T!WO+iMbpDd7;0VayqBC`586YIJia%KO4|;x;meiNfcOQjwa=svcwajj=2)Izkk;rONt^F$PKhM12#%`)$j`<6@l+ok^mzq1XVZdJX=W8iX<cr$!k`IEx+nB6aYK26vdoG;sd!I$^!%Rnk&bA~sW0%4?Ls->*zS^5X|7>IP<8jSP+b<y-g)0+W#)xbWJHDV!Q7#)T@Wj8CdcD~Q2t2>E5FUCR`F0-1Qp#7>=26)!Rj!Cpp0x(w(S*y|ZXJ!e*DN6v^kV~e}1SJ(`^$}@;x>@*asisMeaVE~Q{{brR(sq5zV@9oa_lA{;S^ZxGO{^w7<X7Ok7kTXw8m`<6R3p1VKY0KNAb>6xA{LqvgHCB*rzlQVyC#`OH741%=bW&w{hn(Kh%P7x8AznuPm7{*&HQu?c(&L+*ckBMALV_8K><bW6v|C1<J^A)5a7Gr~8EavC1(V{zAd3T+&5VbERVxq~CNFSIN{rkU!8&lt!+WEfJ(Xtmwsq^MDQQ6tgD<-}u^2%pps~O=_b<Qv!r{mVv8S!wR+U;y3^{H5-7>0G;5`;uslN6GQZP^r2?ID^g8nFs3Z|xIp}BB@PplP@Ino3Kh2lv#nSc@rN2w!P2;z~7=mPC5q{n%t#yXD&yg=iWEaEU20xxuOoDl2oupz^j115)F%paE02;`T`y6JjJ<l9f$#?9Hq+29ZBAD5pcC+gb~ydqZ4v6!5gl4WK$@AI&$09oZ_y}(O7+gD6L-X&p4%nht>VtBC``LhHbzC^=UfcXXUE%44AP9s0V{QNGwB=O+nBo5IGGqx9c+eAO1cTC&&8}j8XxSe$qO;#DVOXE%z$20K~N{*6tF^V;FJ|@ul)HyPw2o*a%$F24oKYlE)4RCD$Yf_kHm>$CPD)BKs$93$jq;qWjes&J$o^0qmv#6x_Er(i2sCt@z<j})<nqP9L>GL%EIrO-m=2Z?AJx}wWIrMymoXU2l!xvCh;ODFMe}2jp&9bJI6u;aa4{j78vJ`E#g`Ae~)Z}g@=E?b)a*$aX*l1MTLjHWQ<%EFibip+Ti5CV*egU;UJP#O2^vOqF-@?J$_PW_(y}<_zVFn*XX3YjYKG*vwvTTwItPS2~^$9^i>n%^A?Xv;gaM3pkTaec}h4cf$w7+O3bFeTGgM1>Qkg?MyN3x&oizyD=Jt@`^wg$}s{P&7k5cBnT{K6p;blj5RCi5T@IvHt7{#^`v^cEV*dt(WukhGVhrFyhXuf_PN9zj$du=oQ|dGV(Lb|I@295z@~zzk&xqeM?sW0sFb);a`yvsVE$mX(lIK#{DINT5Ll&|FqgR#B40mFaLbt-J=aOf9AnwNnk^;Zm5y%eF>Wsfwu493n%esd@0YdLMFqbUoACG8(di!2;rz?s3K4c`|O!F@r?~h5;ChIt&oM0;LTo)7PQw0?PPxD0_f1uSXeFpmYEwDx$0isAajS966T@TV{UZTft&$w+ZsH%b)p&QgIg}!!nVoc!SqWcr?kQ#4Hpn*Nd0P3Ck-7fS+%#t@BGrwUw}sZvx56Ex%U_a22$Xc=jQn-z|MaK&RQ2p9BWo?2|xGT6*QT07Uy_?1Q3OzwRHgj?rp&IL^{%0=B%{=8L8LOKUSr&(y*z;yc;P(A4^17$ry3>@OQp0YKQ3S~}1??zM7rs@Yk#mC9Z0cWQTGfQQfqs^~owo!Qt5qb~_LeYuqFR_Cx<N~3*PD`uOC*;B<FtP-<VE#`dq;=7p@h0B+d#rY!DU{5kW%@73?zo+00EJp23jJ_%^Ay&iq9n8v8GMABQT9LZQoYY!)5n$Ejyt%wNJ|~5wtZ>uKYJRFnSaGx_p-Z_W*;y5C_3AH9nfQ4Q#)aP5Az!hGo7Dv;b`((;tKnW?rx5cImO@8ym@=?*L<zioVf@4(w^u8+wn)t$qP?#2SuZb9AHH)B4y3_URz|@EFI7Jag@oHcYyvrp`Yo?iZ#-{{qVNLOV7E|uslr<-v2fY2EU{iFR<No^Rg~(8vVkK?6;;CKmUVS}eU16*=i`$;xw<?*JNY;1qm>Nsw}-#q*pF`q^jTw4zWhLDd#KARUu!U%k6z#<qwboh5Ad(#YySgKO9KQH000080N7NBT|1k5Wh(#x05AXm04D$d0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SLE@)+VOS9lINaHd{1d(aRTn6S`29{igDO?7oT&X}dkYUJ`X26wd!DW~P5(fZKO9KQH000080N7NBT{TV2{1gBH0KfnM04M+e0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SNMJ{M%cr!5MGBDsWfRM<@5D6KevIi3a08mQ<1QY-O00;osRES-(7NB>B0000$0ssIg0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFGNKyXk~b9kV_VXAPfZea~hD(;Bf@W{f{tDO`$`~s$ROA21Jfo+{c}>0UannHlEj%aG(XJGglbMQBynZOH&9Db5l=q5A%QO?i!o;kWO<2gwjsRk9IbR3PFlUL8aaeRAb(NY@{#u2|&VA*c3LqrhEkg;MLp{u)aR$x=)!m16Ja`%m*Gn{{v7<0|XQR000O8*i?vJOO5oQKmY&$kN^MxCjbBdc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)v3hXk~a^%*hP^AP5A&Kh=mg<#<5<B^U)h?rXAH5V`3H;U#Yau^}x-@r^fO{8w$k`^S?N60<erjZ7PFQbcSDEENt=O9KQH000080N7NBT~BSWaX|n80AK(B04D$d0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SVE@)+V9gM*Zz#t3*|2K_;pujj)>+C;5LqC>%CpkCykQZ)9L=X*cv`|Mi2jQbU$QM-#&A)e|xXFS1tA%fJ9;o`9d{9dR1QY-O00;osRES+k<zfCQ0000m0000d0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFHkOMWq318<1#ekGBD>dGU75w<T5beGECw!Fa;sQWG*9fFtXq>0*V6}rd$9}O9KQH000080N7NBU8^~{zCi#00AK(B04D$d0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SbE@)+V9gN8lz%UE~|67gZBeBa#V$^>LvHW3R2Z)XeVQ3J-TB;t@@fZ8>a(u%pvB^xXtrJyz5m(Ob&O*k4*7<Zy{7_2+1QY-O00;osRES;7{+29d0002M0000e0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFHuD<Xk~aUjX@HCFbD(h`<l>dt<O<g{{I9i)0rH?5`y38L>D?xO>dj{y(MKJWkDKx(O7xc8W)L7$y+f$eBd3mtbK7ueVvbyy4Gk%mIR;7#(c48Gwh)@N~rKXjJiwg%)eoR*IadeP)h>@6aWAK2mshrh+Rnn^V&uL0058x001Ze004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvQAaLlWq37=!4be92n7FB14tMxCo1$`f^oRqYv*o(`HNdp-fTCz1?$R!W@vc7<;)DoWBo7-G97YPz$2K#an22m;$cXXEThu_P)h>@6aWAK2mshrh+S|r7YRTB003YB001Wd004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvRxW5|comGn5r8lZ!~U8khSJb^inIR+G<SN*I%^RVU)a>5)Htc45*=gW#iIjnVxZAJHoEa_uQPo_5)aC54z>H?2T)4`1QY-O00;osRES-CX?p~30000W0RR9f0001XWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFIGn`Xk~ackJ}Z%AP7VMod$|U8K*wje}uLY`0<_u0uuezTRAW5E`Dk)DAWUJ*RY0J!U}jcXESoHHlP@#C4lKMH75nEhMw!|Im%`%74ZNaQ0hcZ6`X2y;0%RDUGqCPlFd^=4&QmIaEy0V1Pb8sRbEg_0|XQR000O8*i?vJM;`$SLjV8(U;qFBCjbBdc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)vpxXk~a6jKK{6Aqc?!od!73I1X^S{|IW*NBgO4wlI@ax>JjhXrWhx;i%$2qp&14%?ZVfrp%l2u#e@;PP8|P#5)x%;Q&xe0|XQR000O8*i?vJxR5hNApigXFaQ7mC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SLE@)+VGfv~OFyJyU;7T^&G6%8^LF_ab14tUDfslbANEWCD08mQ<1QY-O00;osRES-ll-<M}0002M0000f0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)u?!E@)+VGce#XAPE^FF$`f`WHvIFATq$<;xYlv0Wc8&P)h>@6aWAK2mshrh+Qfi_~Cv4002M&001cf004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFGNKyXk~b%kkJi*FbG8do#u+wxK2gbe*|rXrdktC<fkvk703a(2t#=>W6)fim_oBbNCxBLW-+tYU+y6?Wo7pyhuG|b)d`b%1hIj#T;af7i~Yj*<hg+zAB0~A))wbqJ(Mu?qte5f7`~f1dQgNWx*r#Y`<!ymb-Q$m`qJ@$9Z*XH1QY-O00;osRES-OC318|0001x0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)v3hXk~acjKK}SFbD(xOhZBxlyPEI_8*~1P5t3yol(89A>Y-Qk~fIPW&l!(6J~Bg!>0U%*UGY1rfhtHkfWFE<>>$Ugn+)}1yD-^1QY-O00;osRES+<7HRr50001B0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)vFlXk~b_Fyt~$<1#ShvM}T_FyKl{10i!T2@!!yL1ZlqK(as*h>XF?K-$4<h`50PR1J`kY`_HoP)h>@6aWAK2mshrh+QyUrC}cc001xm001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFHkOMWq3<V<FYW|vM_{_X=z->X<P<i22cdVHsDG&0C6D<08mQ<1QY-O00;osRES-q39{uf0001B0000e0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)vXrXk~aaPvbI9<4QK*GB5-oAj3S3%fb*uLbw(NATCf%8cZC*PJ=NZdM#iYjltpuU<ObG08mQ<1QY-O00;osRES;a_^`uT0002M0000f0001XWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)vX?E@)+VZH++^fFKM5@B5k-)bbq>`u`_L8Am)glS7)Mi71lkj%K8x7h-s&53aP1H~fr@2&qvtU>D|-II=%Hkg&R}rRx%3YhW~g&r*;rhJL<M=p!G=xo(|ua05_F0|XQR000O8*i?vJ7L2>QO#lD@kN^MxDF6Tfc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SbM=oe(crA>}5x^h_MDJF!D4CdYBC`FL5CU>xXFrc5A53ZS=}>8i6QacB=oy&|rZavASyH4}t~KAXyvpD{z&Q%&R^r}Pz*p#Jet;bT`~Xl(0|XQR000O8*i?vJ`G;ziGXMYpU;qFBC;$Kec4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SgE@)+VOE%z2HsCTa<Vs5eF)SclFfvX9AqXQGOj;O%RGNbYfhvJofLsHx7ITPVL#SyMFcSb!O9KQH000080N7NBT^R=VT513Q03ZPX04V?f0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvR!1&qWq4JN-3<UC2!r39rvBXNJbHHj5e@}4nh={0C?&~;<emI1A##dO%0b@4qOFdq<OLRKm?Y9fK<-9thD`BZ_k-w6Uc^oi)OEmGIJYuQ>^vg$Xyu(Jj67<XaQjFe-SWFd^GS!al}DU^P)h>@6aWAK2mshrh+RFlVb4nd006)M001Ze004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFIO&TWq4JNu?+w*2m^bjahd=NvHu7kn;_+-E6~}HU|SV|TZK6Dk!b)20(vaTeFqZLbZsp~Eo+E5UN>!MQY-%SLyz`Pa(qnW|7&3915ir=0u%!j000080N7NBUBMCXpKu8P06-rA02KfL00000000000Du7i0001VVqbJ&b89kcUvgz(WMW}sYc6wkP)h*<6ay3h000O8*i?vJJDYoDD*ylhFaQ7mCjbBd0000000000fB~Zk004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvK`v-zcu-3L0u%!j000080N7NBT{TV2{1gBH0KfnM04M+e00000000000Du7#3IG6hWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFGEExXk~a%O928D0~7!N00;osRES-(7NB>B0000$0ssIg00000000000001h0c{EZ0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SOMJ{M%cu-3L0u%!j000080N7NBT}zGhp+Eot0FVFx04D$d00000000000Du8H3jhFiWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFGntDWq43a0Rj{Q6aWAK2mshrh+R)@uyH{E003YB001Wd0000000000004jizY72Wc4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)vFlXk~a%O928D0~7!N00;osRES+k<zfCQ0000m0000d00000000000001h0YwY|0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SaE@)+VP)h*<6ay3h000O8*i?vJt2w#8K>z>%U;qFBCjbBd0000000000fB~}%004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvQ7&j@cu-3L0u%!j000080N7NBUCjQLEM))y0KfnM04M+e00000000000Du8G4FCXkWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFHuD<Xk~a%O928D0~7!N00;osRES+k0`uBN0001x0000e00000000000001h0ptw;0Cr_#bZ>HVFH1OIPBdRcIA3mWa&2L3Usp6=Y+-I?b1^SbM=oe(cu-3L0u%!j000080N7NBU2rrP2|xe<0AK(B04D$d00000000000Du8-4gdglWn*-2a&s?BIA2aQUqm=xZf|mJVQgPlG+%6CZe?>ZFIFySWq43a0Rj{Q6aWAK2mshrh+TYXdjxL)001BX001Ze0000000000004ji^$q|4c4cF9Z*p@lOE_OnG+#tGUv6)5ZDDL*S2SO2VQyt}F)vm}E@)+VP)h*<6ay3h000O8*i?vJM;`$SLjV8(U;qFBCjbBd0000000000fB~ux004GnV{~tFb1zFcUrsb%L^xk=Z*py6Y+qM2Uu<D+WpgnvS1xE}cu-3L0u%!j000080N7NBUAT}lMIitH05AXm04M+e00000000000Du895C8ynWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)u+bXk~a%O928D0~7!N00;osRES-ll-<M}0002M0000f00000000000001h0htg00Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvLq#rVWq43a0Rj{Q6aWAK2mshrh+Qfi_~Cv4002M&001cf0000000000004ji{15;Dc4cF9Z*p@lOE_OnG+#tGUuAf7a%F90UspI^Y+-I?b1^SOMJ{M%cu-3L0u%!j000080N7NBU5F)ebVdLG0FVFx04M+e00000000000Du9(5dZ*oWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)v3hXk~a%O928D0~7!N00;osRES+<7HRr50001B0000e00000000000001h0ZkGB0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvOD<?-cu-3L0u%!j000080N7NBT`*mxVIKeh05AXm04M+e00000000000Du9=5&!^pWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)vUqXk~a%O928D0~7!N00;osRES-q39{uf0001B0000e00000000000001h0WA{%0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvQ7&j@cu-3L0u%!j000080N7NBUFrC+!&(3U0KfnM04V?f00000000000Du9d6952qWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)vX?E@)+VP)h*<6ay3h000O8*i?vJ7L2>QO#lD@kN^MxDF6Tf0000000000fB{An004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFHuJ>Xk~a%O928D0~7!N00;osRES;qhia8G0001B0000e00000000000001h0ooJ*0Cr_#bZ>HVFH1OIPBdRcIA3LWbaG{FWnWh~Uu<D+WpgnvRxW5|cu-3L0u%!j000080N7NBT^R=VT513Q03ZPX04V?f00000000000Du8g6#xKsWn*-2a&s?BIA2aQUqm=xWq5RQWo>0&S2$m6VQyt}F)vm}E@)+VP)h*<6ay3h000O8*i?vJJ+@)bO8@`>zyJUMC;$Ke0000000000fB^&+004GnV{~tFb1zFcUrsb%L^xk%cyw}QZDn6qIA3gGZe?>ZFIO&TWq43a1qJ{B000>P830iT005O100000'
RTL=['qwen35_attention_matmul.v','qwen35_gemv.v','qwen35_requant_dequant.v','qwen35_shared_io_top.v','qwen35_unified_top.v','qwen35_unified_top_quant.v']
STATUS={'stage':'3H-R3','status':'INCOMPLETE','target':'SKY130HD one-lane reduced-buffer accelerator',
        'physical_chip_fabricated':False,'routing_completed':False,'drc_lvs_completed':False,
        'post_route_timing_verified':False,'full_qwen_inference_implemented':False,
        'gate_simulation':'NOT_RUN','floorplanning':'NOT_RUN','global_placement':'NOT_RUN',
        'detailed_placement':'NOT_RUN','warnings':[]}

def sha(x):return hashlib.sha256(x).hexdigest()
def info(s): print(s,flush=True)

def record(cmd,name,timeout=600,cwd=None,env=None):
    info('COMMAND: '+' '.join(str(x) for x in cmd)[:250]);RESULTS.mkdir(parents=True,exist_ok=True)
    try:
        p=subprocess.run(cmd,cwd=str(cwd or WORK),env=env,stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,text=True,errors='replace',timeout=timeout)
        rc,output=p.returncode,p.stdout
    except subprocess.TimeoutExpired as e:
        output=e.stdout or b''
        if isinstance(output,bytes):output=output.decode(errors='replace')
        output+='\nTIMEOUT '+str(timeout)+' seconds\n';rc=124
    (RESULTS/name).write_text(output,encoding='utf-8')
    info('Exit '+str(rc)+'; tail: '+output[-500:].replace('\n',' | '))
    return rc,output

def get_zip():
    candidates=[BASE/'Qwen35_Task3G_SKY130HD_Results.zip',Path.cwd()/'Qwen35_Task3G_SKY130HD_Results.zip']
    for p in candidates:
        if p.is_file():return p
    try:from google.colab import files
    except ImportError:raise RuntimeError('Place your Task3G SKY130HD results ZIP in the current folder.')
    info('Upload the successful Qwen35_Task3G_SKY130HD_Results.zip (not a Task3B or Task3C ZIP).')
    f=files.upload();z=[Path(n) for n in f if n.lower().endswith('.zip')]
    if len(z)!=1:raise RuntimeError('Expected exactly one Task3G ZIP.')
    return z[0]

def extract_verified_source(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise AssertionError('Input ZIP CRC check failed')
        state=json.loads(z.read('status.json'))
        if state['status']!='PASS_SKY130_MAPPED_AREA_ONLY':raise AssertionError('Input ZIP is not successful Task3G')
        if state['library']['sha256']!=LIB_SHA:raise AssertionError('Different SKY130HD library than Task3G')
        mapped_json=json.loads(z.read('rtl/task3a_lane1_top_sky130_mapped.json'))
        directions={}
        instances=mapped_json['modules']['task3a_lane1_top']['cells']
        if len(instances)!=state['designs'][0]['mapped_cells']:raise RuntimeError('Mapped JSON cell count differs from reference')
        for cell in instances.values():
            name=cell['type']; pd=cell['port_directions']
            if set(pd)!=set(cell['connections']):raise RuntimeError('Mapped JSON pin mismatch: '+name)
            if name in directions and directions[name]!=pd:raise RuntimeError('Inconsistent mapped JSON directions: '+name)
            directions[name]=pd
        (RESULTS/'mapped_json_pin_directions.json').write_text(json.dumps(directions,indent=2))
        filemap={n:'rtl/'+n for n in RTL+['task3a_lane1_top.v','task3a_lane4_top.v']}
        filemap['task3a_lane1_top_sky130_mapped.v']='rtl/task3a_lane1_top_sky130_mapped.v'
        for name,src in filemap.items():
            b=z.read(src)
            if name in state['input']['source_sha256'] and sha(b)!=state['input']['source_sha256'][name]:
                raise AssertionError('Original RTL checksum mismatch: '+name)
            if name=='task3a_lane1_top_sky130_mapped.v':
                expected=state['designs'][0]['mapped_verilog_sha256']
                if sha(b)!=expected:raise AssertionError('Mapped netlist checksum mismatch')
            (SRC/name).write_bytes(b)
    STATUS['input_zip_sha256']=sha(path.read_bytes());STATUS['mapped_netlist_sha256']=state['designs'][0]['mapped_verilog_sha256']
    STATUS['input_cell_count']=state['designs'][0]['mapped_cells'];STATUS['input_cell_area_um2']=state['designs'][0]['liberty_area_um2']
    STATUS['source_integrity']='PASS';STATUS['task3g_source_status']=state['status']
    (RESULTS/'Task3G_reference_status.json').write_text(json.dumps({
        'library_sha256':state['library']['sha256'],'source_sha256':state['input']['source_sha256'],
        'mapped_sha256':state['designs'][0]['mapped_verilog_sha256'],
        'one_lane_cells':state['designs'][0]['mapped_cells'],
        'one_lane_cell_area_um2':state['designs'][0]['liberty_area_um2']},indent=2))
    info('Task3G originals verified (RTL and exact 1-lane mapped netlist): PASS')

def fetch_lib():
    lib=SRC/'sky130_fd_sc_hd__tt_025C_1v80.lib'
    if lib.exists() and sha(lib.read_bytes())==LIB_SHA:
        STATUS['liberty_sha256']=LIB_SHA
        return lib
    info('Fetching exact SKY130HD typical-corner Liberty used in Task3G.')
    for trial in range(1,4):
        try:
            with urllib.request.urlopen(LIB_URL,timeout=75) as r:b=r.read()
            if sha(b)!=LIB_SHA:raise RuntimeError('SKY130HD Liberty checksum differs from Task3G')
            lib.write_bytes(b);break
        except Exception as e:
            if trial==3:raise
            info(f'Library attempt {trial} failed: {e}')
    STATUS['liberty_sha256']=sha(lib.read_bytes());info(f'Library checksum PASS ({lib.stat().st_size} bytes)')
    return lib

def unpack_vectors():
    b=base64.b85decode(CORPUS_B85.encode('ascii'))
    if sha(b)!=CORPUS_SHA:raise AssertionError('Frozen historical vectors/tb checksum mismatch')
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        if z.testzip():raise AssertionError('Frozen vector ZIP CRC failure')
        for n in z.namelist():
            out=(TEST/n).resolve()
            if not out.is_relative_to(TEST.resolve()):raise AssertionError('Unsafe test path '+n)
            out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(z.read(n))
    STATUS['vector_integrity']='PASS'

def ensure_iverilog():
    if shutil.which('iverilog') and shutil.which('vvp'):return
    apt=['apt-get'] if os.geteuid()==0 else ['sudo','apt-get']
    rc,_=record(apt+['update','-qq'],'iverilog_update.log',timeout=800)
    if rc:raise RuntimeError('apt update failed before Icarus installation')
    rc,_=record(apt+['install','-qq','-y','iverilog'],'iverilog_install.log',timeout=800)
    if rc or not shutil.which('iverilog'):raise RuntimeError('Icarus Verilog install failed')

def brace_inner(s,offset):
    opening=s.find('{',offset)
    if opening<0:raise ValueError('Missing Liberty body')
    depth=0
    for j in range(opening,len(s)):
        ch=s[j]
        if ch=='{':depth+=1
        elif ch=='}':
            depth-=1
            if depth==0:return s[opening+1:j]
    raise ValueError('Unclosed Liberty braces')

def liberty_boolean(expr, inputs):
    # Liberty Boolean grammar: postfix/prefix NOT, AND (including adjacency), XOR, OR.
    pattern=r"[A-Za-z_][A-Za-z_0-9]*|[01]|[!~&|^()+*']"
    tokens=re.findall(pattern,expr)
    if ''.join(tokens)!=re.sub(r'\s+','',expr):raise RuntimeError('Unsupported Liberty Boolean expression: '+expr)
    i=0
    def peek():return tokens[i] if i<len(tokens) else None
    def pop():
        nonlocal i
        t=peek();i+=1;return t
    def atom():
        t=pop()
        if t in ('!','~'):v='(~'+atom()+')'
        elif t=='(':
            v=combine(0)
            if pop()!=')':raise RuntimeError('Unbalanced Liberty expression: '+expr)
        elif t in inputs:v=t
        elif t in ('0','1'):v="1'b"+t
        else:raise RuntimeError('Unexpected Liberty Boolean token '+str(t)+' in '+expr)
        while peek()=="'":pop();v='(~'+v+')'
        return v
    levels=[{'|','+'},{'^'},{'&','*'}]
    def combine(level):
        if level==len(levels):return atom()
        v=combine(level+1)
        while True:
            t=peek()
            implicit=level==2 and (t in inputs or t in ('0','1','(','!','~'))
            if t not in levels[level] and not implicit:break
            if implicit:op='&'
            else:op={'+':'|','*':'&'}.get(pop(),t)
            v='('+v+' '+op+' '+combine(level+1)+')'
        return v
    out=combine(0)
    if i!=len(tokens):raise RuntimeError('Trailing Liberty expression tokens: '+expr)
    return out

def cell_models(lib):
    # Lightweight, ZERO-DELAY FUNCTIONAL models derived from the exact published
    # Liberty file. No SDF delays, process variation or analog behavior.
    raw=lib.read_text(errors='replace')
    net=(SRC/'task3a_lane1_top_sky130_mapped.v').read_text()
    cells={}
    for m in re.finditer(r'(?m)^\s*(sky130_fd_sc_hd__[A-Za-z0-9_]+)\s+\\?\w+\s*\(\s*',net):
        nm=m.group(1)
        idx=net.find(');',m.end())
        if idx<0:raise RuntimeError('Malformed mapped gate instance')
        cells.setdefault(nm,set()).update(re.findall(r'\.([A-Za-z_][A-Za-z_0-9]*)\s*\(',net[m.end():idx]))
    if len(cells)<35:raise RuntimeError('Too few mapped cell types detected')
    reference=json.loads((RESULTS/'mapped_json_pin_directions.json').read_text())
    if set(reference)!=set(cells):raise RuntimeError('Verilog/JSON cell type discrepancy')
    models=['`timescale 1ns/1ps','// Local ZERO-delay simulation-only SKY130HD cell models; derived from verified Liberty.']
    manifest={}
    for name,pins in sorted(cells.items()):
        m=re.search(r'(?m)^\s*cell\s*\(\s*\"?'+re.escape(name)+r'\"?\s*\)\s*\{',raw)
        if not m:raise RuntimeError('Mapped cell absent from Liberty: '+name)
        cb=brace_inner(raw,m.start())
        pinfo={}
        for pm in re.finditer(r'(?m)(?<!\w)pin\s*\(\s*"?([A-Za-z0-9_]+)"?\s*\)\s*\{',cb):
            pname=pm.group(1)
            if pname not in pins:continue
            body=brace_inner(cb,pm.start())
            direct=re.search(r'\bdirection\s*:\s*(?:"(input|output|inout)"|(input|output|inout))\s*;',body)
            func=re.search(r'\bfunction\s*:\s*"([^"]+)"',body)
            pinfo[pname]={'direction':(direct.group(1) or direct.group(2)) if direct else None,'function':func.group(1) if func else None}
        if set(pinfo)!=pins:raise RuntimeError('Liberty/mapped-pin mismatch for '+name+': '+str(pins-set(pinfo)))
        if {p:v['direction'] for p,v in pinfo.items()}!=reference[name]:
            raise RuntimeError('Liberty vs mapped JSON pin direction mismatch: '+name+' '+str(pinfo)+' vs '+str(reference[name]))
        ports=[];inst=[]
        for p in sorted(pins):
            kind=pinfo[p]['direction']
            if kind not in ('input','output'):raise RuntimeError('Missing input/output direction: '+name+'/'+p)
            ports.append(f'{kind} '+('reg ' if kind=='output' and name.endswith(('__dfxtp_1','__dfrtp_1')) else '')+p)
        if name.endswith('__dfxtp_1'):
            if not {'CLK','D','Q'}.issubset(pins):raise RuntimeError('Unexpected DFF pins '+name)
            inst.append('always @(posedge CLK) Q <= D;')
        elif name.endswith('__dfrtp_1'):
            if not {'CLK','RESET_B','D','Q'}.issubset(pins):raise RuntimeError('Unexpected DFFR pins '+name)
            inst.append("always @(posedge CLK or negedge RESET_B) if(!RESET_B) Q <= 1'b0; else Q <= D;")
        else:
            for p in sorted(pins):
                if pinfo[p]['direction']!='output':continue
                f=pinfo[p]['function']
                if not f:raise RuntimeError('No Boolean function for output '+name+'/'+p)
                expr=liberty_boolean(f,{k for k,v in pinfo.items() if v['direction']=='input'})
                inst.append(f'assign {p} = {expr};')
        if not inst:raise RuntimeError('No output behavior generated for '+name)
        models.append('module '+name+'('+', '.join(ports)+'); '+' '.join(inst)+' endmodule')
        manifest[name]={'pins':sorted(pins),'functional_model':' '.join(inst)}
    mod=TEST/'sky130hd_zero_delay_cells.v';mod.write_text('\n'.join(models)+'\n')
    (RESULTS/'gate_cell_model_manifest.json').write_text(json.dumps(manifest,indent=2))
    STATUS['simulated_cell_types']=len(manifest)
    STATUS['liberty_json_pin_direction_crosscheck']='PASS'
    info(f'Generated {len(cells)} SKY130HD zero-delay functional cell models')
    return mod

def tb_for_lane1():
    text=(TEST/'tb_task2j_readback.sv').read_text()
    before='localparam integer K_MAX=16,N_OUT=8,N_INPUTS=2,MAX_SEQ=8,MAX_DIM=16;'
    if text.count(before)!=1:raise RuntimeError('Frozen TB dimensions changed')
    text=text.replace(before,'localparam integer K_MAX=8,N_OUT=8,N_INPUTS=2,MAX_SEQ=4,MAX_DIM=8;')
    inst=r'qwen35_shared_io_top #\(\.K_MAX\(K_MAX\),\.N_OUT\(N_OUT\),\.N_INPUTS\(N_INPUTS\),\s*\.MAX_SEQ\(MAX_SEQ\),\.MAX_DIM\(MAX_DIM\),\.LANES\(PE_COUNT\)\) dut \(\.\*\);'
    text,n=re.subn(inst,'task3a_lane1_top dut (.*);',text)
    if n!=1:raise RuntimeError('Expected exact frozen DUT instantiation')
    text=text.replace('parameter integer PE_COUNT=4;','parameter integer PE_COUNT=1;')
    f=TEST/'tb_sky130_lane1.sv';f.write_text(text)
    return f

def case_plus(case):
    length,N,D=8,4,8
    args=[f'+L={length}',f'+N={N}',f'+D={D}',f'+MODE4={int("_W4_" in case)}',
          f'+QLEN={16+N*N+N*D}','+READMODE=2']
    keys={'A_FILE':'A','W_FILE':'W','G_FILE':'G','Q_FILE':'Q','K_FILE':'K','P_FILE':'P','V_FILE':'V',
          'QG_FILE':'QG','VG_FILE':'VG','QUANT_FILE':'QE','DEQUANT_FILE':'DE','CLIP_FILE':'CE'}
    return args+[f'+{k}=vectors/{case}/{v}.hex' for k,v in keys.items()]

def simulate_correctness(lib):
    ensure_iverilog();unpack_vectors()
    tb=tb_for_lane1();models=cell_models(lib)
    cases=['K8_N4_D8_normal_W4_lanes1','K8_N4_D8_extreme_W8_lanes1']
    results=[]
    cmds={
       'RTL':['iverilog','-g2012','-s','tb_task2i_shared_bus','-o',str(TEST/'rtl.vvp'),str(tb),str(SRC/'task3a_lane1_top.v')]+[str(SRC/f) for f in RTL],
       'GATE':['iverilog','-g2012','-s','tb_task2i_shared_bus','-o',str(TEST/'gates.vvp'),str(tb),str(SRC/'task3a_lane1_top_sky130_mapped.v'),str(models)]}
    for kind,cmd in cmds.items():
        rc,log=record(cmd,f'compile_{kind}.log',timeout=450,cwd=TEST)
        if rc or re.search(r'Unknown module type|unresolved|(?i:error:)',log):
            raise RuntimeError(kind+' compilation failed; inspect compile log')
        for case in cases:
            rc,log=record(['vvp',str(TEST/('rtl.vvp' if kind=='RTL' else 'gates.vvp'))]+case_plus(case),
                          f'simulation_{kind}_{case}.log',timeout=500,cwd=TEST)
            if rc or 'PASS READBACK POLICY' not in log:raise RuntimeError(kind+' verification FAILED for '+case)
            m=re.search(r'TIMING_BUS_TOTAL cycles=(\d+) accepted_writes=(\d+) accepted_reads=(\d+) outputs=(\d+) read_mode=(\d+)',log)
            if not m:raise RuntimeError('Missing simulation bus counters for '+case)
            cyc,wr,rd,outs,readmode=map(int,m.groups())
            expected=683 if '_W4_' in case else 715
            if cyc!=expected or outs!=64 or rd!=64 or readmode!=2:raise RuntimeError('Incorrect reference count or cycle total '+case)
            results.append({'implementation':kind,'case':case,'cycles':cyc,'outputs':outs,'status':'PASS'})
    for case in cases:
        a=[r for r in results if r['case']==case]
        if len(a)!=2 or len(set(r['cycles'] for r in a))!=1:raise RuntimeError('RTL vs mapped cycle discrepancy '+case)
    with (RESULTS/'gate_level_verification.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=['implementation','case','cycles','outputs','status']);wr.writeheader();wr.writerows(results)
    STATUS['gate_simulation']='PASS_2_RTL_AND_2_MAPPED_CASES';STATUS['verified_outputs_per_simulation']=64
    info('SKY130HD functional gate-level verification: 4/4 PASS (zero-delay models; no SDF).')

def find_openroad():
    options=[shutil.which('openroad'),str(CACHE/'openroad_install'/'bin'/'openroad'),
             str(ORFS/'tools'/'install'/'OpenROAD'/'bin'/'openroad'),
             '/usr/local/bin/openroad','/usr/bin/openroad']
    for name in options:
        if name and Path(name).is_file() and os.access(name,os.X_OK):return str(Path(name).resolve())
    return None

def clone_orfs():
    if (ORFS/'flow'/'platforms'/'sky130hd'/'lef'/'sky130_fd_sc_hd_merged.lef').is_file():return
    CACHE.mkdir(parents=True,exist_ok=True)
    rc,_=record(['git','clone','--depth','1','https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git',str(ORFS)],
                'clone_orfs.log',timeout=1100,cwd=CACHE)
    if rc:raise RuntimeError('Official ORFS repository download failed')
    if not (ORFS/'flow'/'platforms'/'sky130hd'/'lef'/'sky130_fd_sc_hd_merged.lef').is_file():
        raise RuntimeError('SKY130HD LEF missing from official ORFS checkout')

def bootstrap_openroad():
    binary=find_openroad()
    if binary:
        rc,version=record([binary,'-version'],'openroad_existing_version.log',timeout=60)
        if rc==0:
            STATUS['openroad_installation']='EXISTING_EXECUTABLE'
            return binary
    os_release=Path('/etc/os-release').read_text()
    match=re.search(r'^VERSION_ID="?([0-9.]+)"?$',os_release,re.M)
    if not match or 'ID=ubuntu' not in os_release.splitlines():
        raise RuntimeError('This prebuilt installer expects Ubuntu; inspect /etc/os-release.')
    version=match.group(1)
    arch=subprocess.check_output(['dpkg','--print-architecture'],text=True).strip()
    suffix=f'_{arch}-ubuntu-{version}.deb'
    info(f'OpenROAD prebuilt package required: openroad_*{suffix}')
    info('Official download: https://vaultlink.precisioninno.com/')
    # The official download portal may require email authorization. Do not
    # attempt to circumvent it. Allow a manually downloaded package upload.
    candidates=sorted(set(p.resolve() for d in (BASE,CACHE,Path.cwd())
                           for p in d.glob('openroad_*.deb') if p.name.endswith(suffix)))
    if len(candidates)>1:
        raise RuntimeError('Multiple matching OpenROAD DEBs found; retain exactly one package.')
    if not candidates:
        try:from google.colab import files
        except ImportError:raise RuntimeError('Download the official matching OpenROAD DEB into the working directory.')
        uploaded=files.upload()
        candidates=[Path(n).resolve() for n in uploaded if n.startswith('openroad_') and n.endswith(suffix)]
    if len(candidates)!=1:
        raise RuntimeError('Expected exactly one official package matching '+suffix)
    deb=candidates[0]
    rc,meta=record(['dpkg-deb','--field',str(deb),'Package','Architecture','Version'],
                   'openroad_deb_metadata.log',timeout=60)
    fields=dict(re.findall(r'^(Package|Architecture|Version):\s*(.+)$',meta,re.M))
    if rc or fields.get('Package')!='openroad' or fields.get('Architecture')!=arch:
        raise RuntimeError('OpenROAD DEB package metadata or architecture mismatch')
    STATUS['openroad_deb_filename']=deb.name
    STATUS['openroad_deb_sha256']=sha(deb.read_bytes())
    STATUS['openroad_deb_version']=fields.get('Version')
    env=os.environ.copy();env['DEBIAN_FRONTEND']='noninteractive'
    prefix=[] if os.geteuid()==0 else ['sudo']
    rc,_=record(prefix+['apt-get','update'],'openroad_apt_update.log',timeout=600,env=env)
    if rc:raise RuntimeError('apt-get update failed; inspect log')
    rc,_=record(prefix+['apt-get','install','-y',str(deb)],'openroad_prebuilt_install.log',timeout=1800,env=env)
    if rc:raise RuntimeError('Prebuilt OpenROAD install failed; inspect package installation log')
    binary=find_openroad()
    if not binary:raise RuntimeError('Prebuilt package installed but executable not found')
    STATUS['openroad_installation']='PREBUILT_DEB'
    return binary

def place_tcl(lib):
    pdk=ORFS/'flow'/'platforms'/'sky130hd'/'lef'
    tl=pdk/'sky130_fd_sc_hd.tlef';lef=pdk/'sky130_fd_sc_hd_merged.lef'
    for f in (tl,lef):
        if not f.is_file():raise RuntimeError('Required SKY130HD LEF missing: '+str(f))
    tracks=pdk.parent/'make_tracks.tcl'
    if not tracks.is_file():raise RuntimeError('Official SKY130HD routing-track script missing: '+str(tracks))
    # EXACT Task3G mapped netlist: do not silently re-synthesize or change technology.
    cmds=[f'read_lef {{{tl}}}',f'read_lef {{{lef}}}',f'read_liberty {{{lib}}}',
          f'read_verilog {{{SRC/"task3a_lane1_top_sky130_mapped.v"}}}',
          'link_design task3a_lane1_top',
          'puts "TASK3H_LINK_COMPLETE"',
          'create_clock -name core_clock -period 40 [get_ports clk]',
          'set_false_path -from [get_ports rst_n]',
          'set_input_delay -max 2 -clock core_clock [get_ports {cmd_valid cmd_op* k_length* weight_is_int4 seq_len* head_dim* requant_multiplier_q16* dequant_scale_q8* bus_valid bus_write bus_target* bus_addr* bus_wdata*}]',
          'set_output_delay -max 2 -clock core_clock [all_outputs]',
          'initialize_floorplan -utilization 25 -aspect_ratio 1 -core_space 20 -site unithd',
          'puts "TASK3H_FLOORPLAN_COMPLETE"',
          f'source {{{tracks}}}',
          'place_pins -hor_layers met3 -ver_layers met2',
          'set_wire_rc -signal -layer met2',
          'set_wire_rc -clock -layer met3',
          'global_placement -density 0.45',
          'puts "TASK3H_GLOBAL_PLACEMENT_COMPLETE"',
          'detailed_placement',
          'check_placement -verbose',
          'puts "TASK3H_DETAILED_PLACEMENT_COMPLETE"',
          'set b [ord::get_db_block]',
          'set t [ord::get_db_tech]',
          'set box [$b getDieArea]',
          'set u [$t getDbUnitsPerMicron]',
          'puts "TASK3H_DBU_PER_UM $u"',
          'puts "TASK3H_DIE_BBOX_DBU [$box xMin] [$box yMin] [$box xMax] [$box yMax]"',
          'puts "TASK3H_PLACED_INSTANCES [llength [$b getInsts]]"',
          'catch {estimate_parasitics -placement} er',
          'puts "TASK3H_ESTIMATE_PARASITICS $er"',
          'catch {report_design_area} area_result',
          'puts "TASK3H_REPORT_AREA $area_result"',
          'catch {report_checks -path_delay max -group_path_count 2} path_result',
          'puts "TASK3H_PATH_REPORT $path_result"',
          f'write_def {{{RESULTS/"task3h_lane1_placed.def"}}}',
          f'write_db {{{RESULTS/"task3h_lane1_placed.odb"}}}',
          'puts "TASK3H_SAVED_DEF_AND_ODB"']
    tcl=RESULTS/'task3h_exact_gate_place.tcl'
    tcl.write_text('\n'.join(cmds)+'\n')
    return tcl

def run_openroad(binary,tcl):
    rc,log=record([binary,'-exit',str(tcl)],'openroad_placement.log',timeout=2700)
    STATUS['openroad_binary']=str(binary)
    if 'TASK3H_FLOORPLAN_COMPLETE' in log:STATUS['floorplanning']='PASS'
    if 'TASK3H_GLOBAL_PLACEMENT_COMPLETE' in log:STATUS['global_placement']='PASS'
    if 'TASK3H_DETAILED_PLACEMENT_COMPLETE' in log:STATUS['detailed_placement']='PASS_MARKER'
    expected=[RESULTS/'task3h_lane1_placed.def',RESULTS/'task3h_lane1_placed.odb']
    if rc or not all(p.is_file() and p.stat().st_size>10000 for p in expected) or 'TASK3H_SAVED_DEF_AND_ODB' not in log:
        raise RuntimeError('OpenROAD did not complete and save a verified placement. Inspect openroad_placement.log')
    m=re.search(r'TASK3H_PLACED_INSTANCES\s+(\d+)',log)
    if not m or int(m.group(1))!=STATUS['input_cell_count']:raise RuntimeError('Placed instance count differs from original mapped netlist; rejecting status')
    STATUS['placed_instances']=int(m.group(1))
    mm=re.search(r'TASK3H_DIE_BBOX_DBU\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)',log)
    um=re.search(r'TASK3H_DBU_PER_UM\s+(\d+)',log)
    if mm and um:
        xs=list(map(int,mm.groups()));u=int(um.group(1))
        STATUS['die_width_um']=(xs[2]-xs[0])/u;STATUS['die_height_um']=(xs[3]-xs[1])/u
        STATUS['die_area_um2']=STATUS['die_width_um']*STATUS['die_height_um']
    STATUS['detailed_placement']='PASS';STATUS['status']='PASS_SKY130_ONE_LANE_PRE_ROUTE_PLACEMENT'
    info('OpenROAD exact-netlist one-lane floorplan and placement PASS; no routing or signoff.')

def archive_output():
    path=BASE/NAME
    RESULTS.mkdir(parents=True,exist_ok=True)
    (RESULTS/'status.json').write_text(json.dumps(STATUS,indent=2))
    notice=('TASK 3H INTERPRETATION\n'
      'Pre-route one-lane placement of exact Task3G SKY130HD mapped netlist (if PASS).\n'
      'Original PDK library and mapped netlist checked by SHA-256.\n'
      'This is not signoff: no CTS, PDN guarantee, detailed routing, DRC, LVS, or fabrication.\n'
      'No full Qwen inference, measured silicon power or Fmax is claimed.\n'
      'A 40 ns clock target is illustrative and NOT a verified operating frequency.\n'
      'Gate-level behavioral simulations use zero-delay models; not SDF timing.\n'
      'Physical placement is attempted only for one lane; four lanes remain synthesis-only.\n')
    (RESULTS/'INTERPRETATION.txt').write_text(notice)
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(RESULTS.rglob('*')):
            if f.is_file():z.write(f,'results/'+f.relative_to(RESULTS).as_posix())
        m=SRC/'task3a_lane1_top_sky130_mapped.v'
        if m.is_file():z.write(m,'source/task3a_lane1_top_sky130_mapped.v')
        for f in RTL+['task3a_lane1_top.v']:
            p=SRC/f
            if p.is_file():z.write(p,'source/'+f)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
    info('RESULTS ZIP: '+str(path)+' ('+str(path.stat().st_size)+' bytes)')
    try:
        from google.colab import files
        files.download(str(path))
    except ImportError:pass
    return path

def main():
    if RESULTS.exists():shutil.rmtree(RESULTS)
    for f in (WORK,RESULTS,SRC,TEST,CACHE):f.mkdir(parents=True,exist_ok=True)
    try:
        inp=get_zip();extract_verified_source(inp)
        lib=fetch_lib()
        try:
            simulate_correctness(lib)
        except Exception as e:
            STATUS['gate_simulation']='FAILED_OR_UNAVAILABLE'
            STATUS['warnings'].append('Mapped gate functional preflight incomplete: '+str(e))
            # Never mistake simulator setup/model issues for a verified RTL failure.
            raise RuntimeError('Gate-level verification not complete; place stage deferred: '+str(e))
        clone_orfs()
        binary=bootstrap_openroad()
        rc,version=record([binary,'-version'],'openroad_version.log',timeout=60)
        if rc:raise RuntimeError('OpenROAD executable version check failed')
        STATUS['openroad_version']=version.strip()
        rc,commit=record(['git','rev-parse','HEAD'],'orfs_platform_commit.log',timeout=60,cwd=ORFS)
        if rc:raise RuntimeError('Could not establish SKY130 platform provenance')
        STATUS['orfs_platform_commit']=commit.strip()
        tcl=place_tcl(lib)
        run_openroad(binary,tcl)
    except Exception as e:
        STATUS['status']='INCOMPLETE';STATUS['error']=str(e)
        (RESULTS/'ERROR.txt').write_text(traceback.format_exc())
        info('TASK3H INCOMPLETE: '+str(e))
    finally:archive_output()
    if STATUS['status']!='PASS_SKY130_ONE_LANE_PRE_ROUTE_PLACEMENT':
        raise RuntimeError('Task3H did not complete; upload the generated ZIP so logs can be audited.')

if __name__=='__main__':main()
