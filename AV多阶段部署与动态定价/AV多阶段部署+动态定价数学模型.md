### 1. 鐩爣鍑芥暟 (Objective Function)

该模型旨在最大化单个阶段内的运营利润：
$$
\max \quad \mathcal{J} = E_1 \tag{1}
$$



> **说明：** 目标为最大化单阶段净利润（此处以阶段 1 为例），即 $E_1$。

------

### 2. 鏃剁┖缃戠粶杩愯惀绾︽潫 (TSEN Constraints)

姝ら儴鍒嗘弿杩颁簡搴曞眰鑷姩椹鹃┒杞﹂槦鐨勭墿鐞嗘祦鍚戙€佹敹鐩婅绠楀強杞﹂槦鎵╁紶闄愬埗锛?
$$
E_Z = \sum_{e \in \mathcal{E}_Z^M} (p_{i,j,t,Z} \cdot \tau_{i,j} \cdot x_e) - \sum_{e \in \mathcal{E}_Z^{M,R}} c_a \cdot x_e - c_v \cdot F_Z \quad \forall Z \tag{2}
$$

> **璇存槑锛?* 璁＄畻闃舵 $Z$ 鐨勮繍钀ュ埄娑︼紝鐢辫鍗曟敹鍏ュ噺鍘昏溅杈嗙Щ鍔ㄦ垚鏈紙鍚皟搴︼級鍙婅溅闃熷浐瀹氭寔鏈夋垚鏈粍鎴愩€?

$$
\sum_{i=1}^{N} x_{e_{i,1,Z}^{SC}} = F_Z, \quad \forall Z, i \in \mathcal{N} \tag{3}
$$

> **璇存槑锛?* 闃舵璧峰绾︽潫锛岃姹傛椂绌虹綉缁滄簮鐐规祦鍑虹殑鎬昏溅杈嗘暟绛変簬璇ラ樁娈甸儴缃茬殑杞﹂槦鎬昏妯?$F_Z$銆?

$$
\Delta F_Z \le \frac{\sum_{k=1}^{Z-1} E_k + E_{give}^Z}{c_v}, \quad \forall Z \in \{2,3,4\} \tag{4}
$$

> **璇存槑锛?* 杩愬姏鎵╁紶绾︽潫锛岃瀹氭柊澧炶溅杈?$\Delta F_Z$ 闇€鍙楅檺浜庡墠鏈熺疮璁″埄娑︿笌澶栭儴杩藉姞鎶曞叆璧勯噾涔嬪拰銆?

$$
F_Z = F_{Z-1} + \Delta F_Z, \quad \forall Z \tag{5}
$$

> **璇存槑锛?* 杞﹂槦瑙勬ā鐘舵€佽浆绉绘柟绋嬶紝褰撳墠闃舵杞﹂槦鐢卞墠涓€闃舵瀛橀噺涓庢湰闃舵澧為噺鏋勬垚銆?

$$
x_{e_{i,j,t,Z}^M} \le D_{i,j,t,Z}, \quad \forall e \in \mathcal{E}_Z^M \tag{6}
$$

> **璇存槑锛?* 闇€姹傝鐩栫害鏉燂紝鏈嶅姟寮т笂鐨勫疄闄呮祦閲忥紙鎺ュ崟閲忥級涓嶅緱瓒呰繃骞冲彴鍦ㄨ鏃剁┖鐐圭殑棰勬祴闇€姹傞噺銆?

$$
\sum_{e \in \mathcal{E}_{v,Z}^{-}} x_e - \sum_{e \in \mathcal{E}_{v,Z}^{+}} x_e = 0, \quad \forall v \in \mathcal{V} \tag{7}
$$

> **璇存槑锛?* 鏃剁┖娴佸钩琛＄害鏉燂紝纭繚姣忎釜鏃剁┖鑺傜偣 $v$ 鐨勮溅杈嗘祦鍏ラ噺涓庢祦鍑洪噺鐩哥瓑銆?

$$
\sum_{i=1}^{N} x_{e_{i,1,Z}^{SC}} = \sum_{i=1}^{N} x_{e_{i,T,Z}^{SK}}, \quad \forall Z \tag{8}
$$

> **璇存槑锛?* 鎬婚噺瀹堟亽绾︽潫锛岀‘淇濋樁娈靛紑濮嬫椂鎶曞叆鐨勮溅杈嗕笌闃舵缁撴潫鏃跺洖鏀剁殑杞﹁締鎬绘暟涓€鑷淬€?

$$
P_{\min}^Z \le p_{i,j,t,Z} \le P_{\max}^Z, \quad \forall i, j, t, Z \tag{9}
$$

> **璇存槑锛?* 瀹氫环鍖洪棿绾︽潫锛岄檺鍒跺姩鎬佸畾浠峰湪鍚堢悊鐨勫競鍦轰环鏍艰寖鍥村唴娉㈠姩銆?

------

### 3. 闇€姹傞€夋嫨涓庡彛纰戞ā鍨?(Discrete Choice & WOM)

姝ら儴鍒嗗埢鐢讳簡鐢ㄦ埛琛屼负瀵瑰畾浠峰拰鍙ｇ鐨勫井瑙傚搷搴旓細
$$
V_{i,j,t,Z}^a = \beta_1 p_{i,j,t,Z} \cdot \tau_{i,j} + \beta_2 WOM_Z^a \tag{10}
$$

> **璇存槑锛?* 鏈钩鍙?AV 鏈嶅姟鐨勭‘瀹氭€ф晥鐢ㄥ嚱鏁帮紝鐢辫绋嬫€讳环锛堝崟浠?\times$鏃堕暱锛夊拰骞冲彴鍙ｇ鍏卞悓鍐冲畾銆?

$$
P_{i,j,t,Z} = \frac{\exp(\delta V_{i,j,t,Z}^a)}{\exp(\delta V_{i,j,t,Z}^a) + \exp(\delta V_{i,j,t,Z}^o)} \tag{11}
$$

> **璇存槑锛?* 閲囩敤 Multinomial Logit (MNL) 妯″瀷璁＄畻鐢ㄦ埛鍦ㄧ珵浜夌幆澧冧笅鐨勫钩鍙伴€夋嫨姒傜巼銆?

$$
D_{i,j,t,Z} = UN_{i,j,t,Z} \cdot P_{i,j,t,Z} \tag{12}
$$

> **璇存槑锛?* 鏈钩鍙板疄闄呮綔鍦ㄩ渶姹傞噺锛岀敱璇ユ椂绌虹偣浣跨敤 AV 鐨勬€荤敤鎴风兢涓庨€夋嫨姒傜巼鐩镐箻寰楀嚭銆?

$$
WOM_Z^a = \lambda_1 \sum_{e \in \mathcal{E}_{Z-1}^M} x_e - \lambda_2 \sum_{i,j,t} (D_{i,j,t,Z-1} - x_{e_{i,j,t,Z-1}^M}) \tag{13}
$$

> **璇存槑锛?* 鍙ｇ鏇存柊鏈哄埗锛岀敱涓婁竴闃舵鐨勬湇鍔″畬鎴愭€婚噺锛堟鍙嶉锛変笌鏈弧瓒崇殑闇€姹傜己鍙ｏ紙璐熸儵缃氾級鍏卞悓鍐冲畾銆?

------

### 4. 甯傚満鎵╂暎妯″瀷 (Bass Diffusion)

姝ら儴鍒嗘弿杩颁簡 AV 鎶€鏈湪甯傚満涓殑瀹忚娓楅€忚繃绋嬶細
$$
\Delta UN_{i,j,t,Z} = \left( p + q \frac{UN_{i,j,t,Z-1}}{M_{i,j,t}} \right) (M_{i,j,t} - UN_{i,j,t,Z-1}) \tag{14}
$$

> **璇存槑锛?* Bass 鎵╂暎鏂圭▼锛屾弿杩版柊鐢ㄦ埛澧為暱鍙楀垱鏂帮紙$p$锛夊拰妯′豢锛?q$锛夋晥搴旈┍鍔ㄣ€?

$$
UN_{i,j,t,Z} = UN_{i,j,t,Z-1} + \Delta UN_{i,j,t,Z} \tag{15}
$$

> **璇存槑锛?* 闃舵闂寸敤鎴锋笚閫忔€婚噺鐨勮凯浠ｅ叕寮忋€?

------

### 5. 鍙橀噺瀹氫箟鍩?(Variable Domains)

$$
$$F_Z, x_e \in \mathbb{N}^+; \quad D_{i,j,t,Z} \ge 0; \quad p_{i,j,t,Z} \in \mathbb{R}^+ \tag{16}
$$

> **璇存槑锛?* 鍐崇瓥鍙橀噺鐨勫彇鍊艰寖鍥寸害鏉燂紝纭繚杞﹁締鏁般€佹祦閲忎负姝ｆ暣鏁帮紝瀹氫环鍜岄渶姹備负闈炶礋瀹炴暟銆?


