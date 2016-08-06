# 一种基于数据挖掘技术的邮件过滤方法
> Abstract:	We received spam emails everyday. Being exposed to spam email cost us much time. It is important to filter out the spam email. The spam emails may exhibit different patterns from the ham email (non-spam). By mining the underlying patterns from spam and ham emails, one may be able construct a model to automatically identify the potential spam emails from the incoming e-mails. I extracted 300 features and I used Naïve Bayes, Decision Trees and some other methods to build the model. The predicted results of this model reached high scores on Precision、AUC、F1 and Recall.

> Key words:	spam; data mining; mail filter; Naïve Bayes; Decision Trees

> 摘  要:	我们每天收到的很多垃圾邮件会花费我们很多时间，因此如何过滤这些垃圾邮件就显得非常重要。这些垃圾邮件和非垃圾邮件相比，可能会显示出一些不同的特征。因此我们可以通过挖掘垃圾邮件和非垃圾邮件的这些潜在特征，从而建立一个模型，从收到的邮件中识别潜在的垃圾邮件。我提取了300个特征，采用了朴素贝叶斯，决策树等方法建模，预测结果在Precision、AUC、F1、Recall等评价指标上都取得了很好的成绩。

> 关键词:	垃圾邮件;数据挖掘;邮件过滤;朴素贝叶斯;决策树

## 1. 理解邮件过滤问题
### 1.1  	快速了解训练数据
邮件数据由老师提供，具体来源未知，查看部分垃圾邮件和非垃圾邮件，大致可以得出以下这些结论：
1.	非垃圾邮件中，@enron.com 这个后缀的邮箱名出现很多，这个数据集中有很大一部分来自当年的安然事件中流出的管理层往来邮件，因此enron这个关键词对于这个数据集而言是一个很不错的特征。抛开enron这个关键词，如果发送方和接收方属于同一个邮箱域名，且这个域名不是Gmail、outlook等公共的邮件系统的话，一般就是某个组织、公司内部的来往邮件，因此这些邮件只有极小的可能是垃圾邮件。
2.	不少垃圾邮件都有HTML标签，一般正常往来邮件多为纯文本，HTML标签不太可能出现，这应该是垃圾邮件和非垃圾邮件之间一个具有普遍意义的差别。
3.	垃圾邮件中一般只有From和To两个邮箱地址，而正常邮件可能会出现多个邮箱地址，这是因为垃圾邮件一般由服务器自动发送，不存在抄送，群发之类的情况，而正常的邮件则可能出现抄送，群发的情况。
	
手工查看基本上只能得到这些信息，这些可以作为预测的规则，但是显然太粗糙了，而且如果真的像规则1那样，以enron作为关键词的话，这个模型的泛化性能就太差了，况且enron公司已经破产，真的要用在现在的邮件系统上做过滤，已经完全没有意义了。

### 1.2  	特征提取的要求
1.1的三条规则就是很好的三个特征，我希望尽可能多地提取这样的特征，这些特征在垃圾邮件或者非垃圾邮件中具有普遍性，且使得垃圾邮件和非垃圾邮件在这个特征上具有明显的差异。当我们将很多个差异明显的特征综合来分析的时候，垃圾邮件和非垃圾邮件的区分度将会非常明显。

我预先根据enron这个关键词做了一遍预测，凡是带有enron关键词的邮件直接判定为非垃圾邮件，不带的就判定为垃圾邮件，提交结果显示查准率是93%，也就是说我挖掘的准确率至少应该在93%以上，否则还不如一条简单的规则来得有用。测试集一共有14000个左右的邮件，我预计至少要上百个特征，而特征太多则会影响运行效率。要找出这上百个特征，光靠人为想规则肯定是不够的，基于垃圾邮件和非垃圾邮件在用词上的不同，我们可以想办法提取出那些在垃圾邮件和非垃圾邮件中出现频率有显著差异的词，或者准确地说是字符串，作为特征。
	
其中有一点需要格外注意，html标签往往在一封邮件中会出现很多，比如说几乎所有带html标签的垃圾邮件里都有<html>、<div>等html文件中最基本的标签，在词频统计的时候就会统计到<html>和<div>都在垃圾邮件中出现很多次，而在非垃圾邮件中几乎不出现，但是不应该把这两个词都作为特征，因为它们之间具有非常明显的相关性，所以我们在选取特征的时候，还有一个要求就是各个特征之间没有显著的相关性。
	综上，特征提取应满足两个要求：
1.	垃圾和非垃圾邮件在该特征上有显著差异。
2.	特征在垃圾邮件或非垃圾邮件中具有普遍性。
3.	尽可能减少特征之间的相关性。

### 1.3  	挖掘方法选择的要求
经过特征提取后，实际上整个问题就转化成了一个简单的二分类问题，处理二分类问题的方法很多，LDA、SVM、朴素贝叶斯、决策树等等都可以，kNN之类速度比较慢的懒惰学习方法就不考虑了。由于单单靠一个enron关键词就能达到93%的准确率，因此各种方法得到的结果差异可能会比较小，所以同等预测结果的情况下，选择一个效率高的方法就可以了。到底选哪个方法还是得看具体的测试结果才知道了。

## 2.特征提取和挖掘方法的选择
### 2.1  	词频统计
根据1.2中的提取要求，特征首先要满足的就是具有普遍性，因此我利用hadoop做了一次词频统计（未使用停词表），然后将统计结果按词频由高到低排序，两者排名前20的词如下：

Word(spam) | Times | Word(ham) | Times
---|---|---|---
the|14212|the|71603
to|13726|to|51610
=|12613|and|36357
and|11180|of|34647
of|10152|a|26200
a|7894|in|24436
in|7455|for|21177
your|7311|on|17705
you|6991|is|16462
is|5877|that|15106
for|5507|I|13930
Content-Type:|4375|you|12770
this|3931|Subject:|12460
be|3324|To:|12293
that|3205|be|12226
<td|3113|Enron|11678
with|2936|with|11414
or|2903|will|11363
from|2875|have|10609
Content-Transfer-Encoding:|2808|>|10422

关于这个结果有几点值得注意：
1.	Times没有参考价值，排名才有。因为ham和spam两个数据集文件数量相差很多。
2.	Html相关的词在spam中出现很多，且排名靠前，这些高相关性的词只需要一个就可以了，或者只统计html标签的个数。
3.	不可以选择the，to等在spam和ham中排名相差无几的词作为关键词。
4.	I、enron等只有一边有的词可以作为候选的特征。

### 2.2  	特征提取的思路
之前提到我们需要找在垃圾和非垃圾邮件中有显著差异的特征，究竟什么样的差异是显著的？我们需要一个指标来衡量垃圾邮件和非垃圾邮件，在某个特征上差异到底有多大。
我们定义如下距离：


```math
D(Attr)=|spamRank(Attr)-hamRank(Attr)|
```

Attr即Attribute的缩写，表示某个特征，D(Attr)求的是它在ham和spam两个词频统计结果中的排名差的绝对值，如果这个值越大，说明这个特征在spam和ham邮件中有显著的差异。但是有一个前提，那就是这个特征必须同时出现在spam和ham的词频统计结果中，比如说enron这个关键词，在spam中的出现次数是0，那么对于这样的词，理论上讲应该给它一个无穷大的距离，很显然我这样会得到很多无穷大的距离，那怎么在这些无穷大中选最好的那些词作为候选集？我们显然不希望某个在spam中只出现了较少次数的词，但是ham中没有的词被选做特征值，前面特征提取要求里的第二点：特征要在垃圾邮件或者非垃圾邮件中具有普遍性，因此，同为无穷大，选词频高的词作为特征值。
综上，特征提取的具体方法如下：
1.	计算每个词在两个词频统计中排名差的绝对值，取绝对值大的作为特征值。
2.	只在单边出现的词，取词频高的作为特征值。

### 2.3  	挖掘方法的选择
各种挖掘方法的差异可能并不大，但是基于经验以及数据集的特点，我认为决策树方法应该会有最好的效果。理论上，朴素贝叶斯要求各个特征之间相互独立，但是在这个训练集中我们很难去验证特征与特征之间是否相互独立，这会给朴素贝叶斯的分类正确性带来一定的影响。而决策树则不存在这个问题，决策树虽然速度不及朴素贝叶斯快，但是也在可以接受的范围内。

## 3.工程简介
### 3.1  	概述
项目采用java实现，借助了weka来进行建模和预测。依赖的两个词频统计结果，使用了Hadoop的wordcount完成，不包含在工程目录中。需要手动使用weka来训练建模，生成.model文件后，程序即可进行预测。详细的代码解释可以查看附录。

### 3.2工程目录
整个工程一共有6个java文件，文件名与对应功能如下：

文件 | 描述
---|---
文件名|功能
getAttribute|计算训练集和测试集在每个特征上的值
getKeyWord|生成特征
Predict|预测，生成结果文件
Rank|排名类，包含词，出现次数，排名三个成员变量
Record|记录类，记录某个样本在所有特征下的值
txt2String|读文件函数，将txt文件内容转成一个字符串

其他辅助文件：

文件| 描述
---|---
result.txt|预测结果，用于直接提交。
newham.txt|ham训练集的词频统计文件，文件有三列数据：词，排名，次数。按照次数从高到低排，剔除了出现次数小于20的词。
newspam.txt|spam训练集的词频统计文件，格式同上。
NewRegex.txt|存放特征，由getKeyWord生成。
Regex.txt|存放我手工挑选的特征。
Train.arff|根据特征生成的训练数据，由getAttribute生成。
Test.txt|根据特征生成的测试数据，由getAttribute生成。
vi.model|由weka训练得到的模型，vi的i表示数字，比如v0表示第0个版本的模型。
weka.jar|Weka的jar包，调用其接口来预测。

## 4.挖掘结果与不同模型的比较
### 4.1  	挖掘流程
首先运行getKeyWord.java，得到一组特征，摘取NewRegex.txt前20个词如下，这个结果看起来还可以，没有看到html相关的词，人名较多，垃圾邮件里一般不太会有人名，enron关键词没有做过滤，因此出现了三个带enron的特征，自动生成的特征虽然比不上人挑选的，不过只要可以用就行了。

Attr | Attr 
---|---
Enron's|vince.kaminski@enron.com
Tom|Farmer
Gary|electricity
Davis,|Williams
March|Vince
Kevin|Thanks,
Jul|Sally
john.anderson@enron.com,|March
dfarmer.nsf|Alias:
Monday,|markets

运行getAttribute.java，生成训练集和测试集(大约需要5分钟)。我们可以稍微看一下生成的训练文件（如下图），其中第一列是html标签的个数，第二个是enron这个词的个数，第三个是附件的个数，之后就是自动生成的特征了，总的来看是一个比较稀疏的矩阵。
![image](https://raw.githubusercontent.com/Wayne1234/pics-for-wiki/master/DM.png)
现在打开weka.jar，载入训练集，选择决策树算法，J48，使用默认参数，设置5折交叉验证。训练结果如下。正确率已经达到了100%，TP Rate、FP Rate、Precision、Recall、F-Measure、ROC Area所有指标都达到了1，看起来这个模型在训练集上已经是最好了。经过我的多次试验，必须要在weka上得到全1的模型，才有可能在网站上提交的时候得到全1的结果，因此如果weka的结果不全为1的话，都不用跑Predict.java了，改学习方法，调参数吧。
将这个训练好的模型保存保存为v11.model，在Predict.java载入模型的地方填上这个模型的名字。然后运行Predict.java，得到result.txt，这就是预测结果。上传到老师提供的测试网站上，在所有指标上都达到了1。
![image](https://raw.githubusercontent.com/Wayne1234/pics-for-wiki/master/_DM_2.png)

### 4.2 不同模型比较
根据4.1中生成的训练集，更换不同的学习算法来建模，结果如下。除了DMNBText以外都取得了非常好的学校效果，DMNBText在weka中用训练集测试达到了100%正确率，但是提交到网站上后结果相当差，说明出现了过拟合问题，泛化性能变得很差。朴素贝叶斯的结果没有想象中的那么好，说明特征值在选取的时候，独立性还是稍微差了一点。对于其他学习算法，大部分都取得了全1的得分，因此也无从比较，除了IBk和RandomForest稍微慢一点外，并没有其他差距。由此可以看出一个好的训练集比什么算法都有用，与其碰运气不断试学习算法，调参数，不如花点功夫在特征的选取，训练集的生成上。

学习算法|Weka正确率|AUC|F1|Precision|Recall
---|---|---|---|---|---
NaiveBayes|99.18%|0.98899|0.98543|0.98785|0.98302
DMNBText|100%|0.97505|0.92357|0.85799|1
BayesNet|100%|1|1|1|1
SVM|100%|1|1|1|1
RBFNetwork|99.72%|0.99924|0.99928|0.99942|0.99914
IBk|100%|1|1|1|1
OneR|100%|1|1|1|1
DecisionStump|100%|1|1|1|1
J48|100%|1|1|1|1
NBTree|100%|1|1|1|1
RandomTree|99.96%|0.99356|0.99191|0.99594|0.98791
RandomForest|100%|1|1|1|1

## 5.总结
花了三天时间，从看第一个训练集中的邮件，到现在报告写到总结的地方，不过瘾啊，感觉这次的挖掘任务并没有什么挑战性。这学期同时选修了数据挖掘和机器学习，对常见的学习算法有了一个了解，也差不多都手动实现了一遍。当我现在回过头来看，发现在处理实际问题的时候，这些学习算法本身其实并不重要，应该从原始数据中提取那些特征、如何构建一个好的训练集更加重要。对于样本丰富、特征独立性强的数据，换什么算法预测的准确率都不会差太多，在数据样本有限，且特征难以提取的情况下才是真正考验水平的时候。
最早我的代码只有3个特征（html标签、enron关键词、附件数），是用一个字符串写死的，基于这三个特征得到的准确率也只有94%。而且当时只有getAttribute和Predict两个部分，想要添加特征非常麻烦，得到处改参数。所以我当天晚上就把整个工程重构了一遍，添加了getKeyWord部分，这样就可以自动化生成特征关键词，getKeyWord、getAttribute和Predict一环扣一环， 逻辑也比较清晰，将特征生成、计算特征值、预测三个过程都实现了自动化，建模考虑到用weka手工选择学习算法会更加方便一点。
收获不少，也算是给这个学期数据挖掘课程的学习画上了一个圆满的句号。



## 附：代码详解
### 1.Record类
Record类有两个成员变量，一个是特征数AttrNum，int型，这里设置为300。然后是一个数组，大小为AttrNum+1，用于存放这AttrNum个特征的具体值，以及类别标记（-1和1）。其他是一些辅助函数。

```
public class Record {
    public int AttrNum=300;
    public int[] Attr=new int[AttrNum+1];
    public Record(int Num) {
        this.AttrNum=Num;
    }
    public Record() {
        this.AttrNum=300;
    }
    public int getAttrNum() {
        return AttrNum;
    }
    public void printRecord() {
        for (int i=0; i<=AttrNum; i++) {
            System.out.print(Attr[i]+"\t");
        }
        System.out.println();
    }
}
```
### 2.Rank类
Rank类实际上就是一个结构体，只保存三个参数，词，出现次数，排名。

```
public class Rank {
    public String word;
    public int times;
    public int Rank;
}
```

### 3. 	txt2String类
这个类里面只有一个读文件函数，参数是文件路径，返回值是一个String类型的变量，存储的是该文件的内容。

```
public class txt2String {
    public static String readFile(File file) {
        String result = "";
        try {
            BufferedReader br = new BufferedReader(new FileReader(file));
            String s = null;
            while ((s = br.readLine())!=null) {
                result = result + "\n" +s;
            }
            br.close();
        } catch (Exception e) {
            e.printStackTrace();
        }
        return result;
    }
}
```

### 4. 	getKeyWord.java：特征关键词的生成
所有全局变量如下：

类型|名称|说明
---|---|---
ArrayList<Rank> |hamRank|用于存放ham的词频统计结果
ArrayList<Rank>|spamRank|用于存放spam的词频统计结果
ArrayList<Rank>|diffRank|用于存放词和它的距离值
String|hamPath|ham词频统计文件的路径
String|spamPath|spam词频统计文件的路径

所有函数如下：

函数名|功能
---|---
writeRegex|将生成好的特征写到文件NewRegex.txt中
legalCheck|对候选的特征做合法性检查，以及过滤掉大量html标签
getDiff|计算每个词的距离
Find|查找某个词是否已经被加到了diffRank中
readRank|读取两个词频统计文件

#### Main函数：

先读取两个Rank文件，0和1分别对应newspam和newham两个词频统计文件。然后下面是一个Comparator，用于对diffRank排序，排好序之后调用writeRegex输出特征文件。

```
public static void main(String[] args) throws IOException {
    readRank(0);
    readRank(1);
    getDiff();
    Comparator<Rank> comparator = new Comparator<Rank>() {
        public int compare(Rank r1, Rank r2) {
            return r2.Rank - r1.Rank;
        }
    };
    Collections.sort(diffRank, comparator);
    writeRegex();
}
```
#### getDiff函数:

首先遍历hamRank，对每个词做合法性检查，在legalCheck函数中我定义的正则式是"\\(|\\)|<|>"，把圆括号和尖括号都过滤掉了，过滤圆括号是因为在做正则匹配的时候，含有圆括号的正则表达式会报错，过滤尖括号是因为要把HTML标签过滤掉。然后设置一个标记位find，在spamRank里做遍历，如果找到了相同词的话就把find置为true，然后计算同一个词的排名差的绝对值（这里为了方便就直接用Rank这个成员变量来存储这个差值了），将这个词和排名差加到diffRank数组中。对于hamRank中独有的词，find就一直是false，那么我们直接将Rank赋值为100000，存到diffRank里就行了，这里根据出现次数做了一次过滤，必须要出现次数大于1000的才会被加到diffRank中。而赋值为100000是因为，hamRank有10000多条记录，spamRank里有4000多条记录，也就是说如果某个词在两个排名中都有的话，它的差值最大也就是10000多，用100000来表示前面提到的无穷大已经足够了。再就是遍历spamRank了，这个时候只要统计spamRank中独有的词就行了，直接将距离赋值为100000，筛选出现次数超过500的词加到diffRank中。

```
public static void getDiff() {
    for (Rank rank : hamRank) {
        if (legalCheck(rank.word)) {
            boolean find = false;
            for (Rank scan : spamRank) {
                if (rank.word.equalsIgnoreCase(scan.word)) {
                    find = true;
                    Rank r = new Rank();
                    r.word = rank.word;
                    r.Rank = abs(rank.Rank - scan.Rank);
                    diffRank.add(r);
                    break;
                }
            }
            if (!find) {
                if (rank.times > 1000) {
                    Rank r = new Rank();
                    r.word = rank.word;
                    r.Rank = 100000;
                    diffRank.add(r);
                }
            }
        }
    }
    for (Rank rank : spamRank) {
        if (legalCheck(rank.word)) {
            if (!Find(rank.word)) {
                if (rank.times > 500) {
                    Rank r = new Rank();
                    r.word = rank.word;
                    r.Rank = 100000;
                    diffRank.add(r);
                }
            }
        }
    }
}
```

#### writeRegex函数
这个函数不仅仅做了将关键词写到文件的工作，还有特征的选取。实际上我只选了297个关键词，剩下的3个特征是我自己定的规则：1. enron关键词的个数；2. Html标签的个数；3. zip,pdf,doc等附件的个数。经过getDiff得到的候选特征大约有2300个，将这些词按照距离（也就是Rank）从高到低排序，大约有160个词的Rank值是100000，于是我从这160个词中随机选了147个，剩下150个词从Rank值不等于100000的词里，按Rank值从高到低取150个，最后写到文件里。 

```
public static void writeRegex() throws IOException {
    File out = new File("NewRegex.txt");
    if (out.exists()) {
        out.delete();
    }
    if (!out.exists()) {
        out.createNewFile();
    }
    FileWriter fileWritter = new FileWriter(out.getName(), true);
    BufferedWriter bufferWritter = new BufferedWriter(fileWritter);
    ArrayList<Rank> temp = new ArrayList<>();
    for (Rank rank : diffRank) {
        if (rank.Rank == 100000)
            temp.add(rank);
    }

    for (int i = 0; i < 147; i++) {
        String word = null;
        int index = ((int) (random() * 172131)) % temp.size();
        System.out.println(index);
        word = temp.get(index).word;
        bufferWritter.write(word + "\n");
    }
    int count = 0;
    for (Rank rank : diffRank) {
        if (count < 150) {
            if (rank.Rank != 100000) {
                count++;
                bufferWritter.write(rank.word + "\n");
            }
        }
    }
    bufferWritter.close();
}
```

### 5.getAttribute.java：计算特征值
所有全局变量如下：


类型|名称|说明
---|---|---
static int |LINES|=14926，测试文件的行数
static int|hamLINES|=7636，ham的记录数
static int|spamLINES|=2332，spam的记录数
static int|AttrNum|特征数，和Record中的一致
ArrayList<String>|Regex|存放所有特征用于正则匹配
Instances|S_datasetHeader|Arff文件头
ArrayList<Record>|RecordList|存放训练集
ArrayList<Record>|TestList|存放测试集
String|regexPath|存放特征的文件的路径

所有函数如下：
函数名|功能
---|---
getRegex|读取NewRegex.txt，将其中的特征加到Regex数组中，以及3个自定的特征：html标签，enron，附件，都是正则表达式的形式。
writeTestData|输出提取好特征值的测试文件
writeTrainData|输出提取好特征值的训练文件
getTrainData|遍历训练集中的每个文件，调用getSingleTrainData，计算每个文件在每个特征下的值，加到对应的数组中。
getSingleTrainData|读取训练集中的单个文件，调用getSingleAttrValue函数计算该文件在每个特征下的值，并将其加到RecordList中。
getSingleTestData|功能同getSingleTrainData，但没有类别标记。
getTestData|遍历测试集中的每个文件，调用getSingleTestData，计算每个文件在每个特征下的值，加到对应的数组中。
getSingleAttrValue|正则匹配单个文件在某个特征下有多少个匹配成功的字符串。
datasetHeader|生成arff文件头。

#### Main函数：
先调用getRegex，读取所有的特征，然后读取训练文件和测试文件，计算出每个文件在每个特征下的值，最后输出训练集和测试集。

```
public static void main(String[] args) throws IOException {
    getRegex();
    getTrainData();
    getTestData();
    writeTrainData();
    writeTestData();
}
```

下面就挑几个比较重要的函数详细说明一下

#### getSingleAttrValue函数
输入参数第一个是正则表达式，第二个是以字符串形式存储的单个文件内容。Count用于计数在该文件中匹配到的个数，最后返回count值。说是正则其实大多数就是简单的字符串匹配，匹配html标签的写法是”</.+?>”，这是一种比较粗糙的写法，加“/”匹配的是一对html标签的结束标签，这么写是因为很多邮件的收件人，发件人都是用”<xxx@xxx.com>”这样的写法，如果不加”/”的话这些也会被匹配进去，当然像<img src=”XXX.jpg”> 这种就匹配不到，除此之外，html相关的还有比如alignment、px、Content-type等等关键词，要想把这些关键词都一个个剔除掉靠手工的话工作量其实并不小，好在从最终的预测结果来看，单单过滤掉这些html标签就足够了。

```
public static int getSingleAttrValue(String regex,String file) {
    int count=0;
    Pattern pattern = Pattern.compile(regex, Pattern.CASE_INSENSITIVE);
    Matcher matcher=pattern.matcher(file);
    while (matcher.find()) {
        count++;
    }
    return count;
}
```

#### getSingleTrainData函数
该函数的参数是文件名，flag指示了这个邮件是垃圾邮件还是非垃圾邮件。利用txt2String函数读取文件，然后遍历整个特征数组，求出该文件在每个特征下的值，最后加上flag，添加到RecordList中即可。

```
public static void getSingleTrainData(String fileName,int flag) {
    Record Re=new Record();
    File file = new File(fileName);
    String s = txt2String.readFile(file);
    for (int i=0; i<AttrNum; i++) {
        Re.Attr[i]=getSingleAttrValue(Regex.get(i),s);
    }
    Re.Attr[AttrNum]=flag;
    RecordList.add(Re);
}
```

#### getTrainData函数
getTrainData函数遍历ham和spam两个训练集，调用getSingleTrainData时传入的第二个参数注意非垃圾邮件是-1，垃圾邮件是1。

```
public static void getTrainData() {
    for (int i=1; i<=hamLINES; i++) {
        System.out.println("ham Get"+i);
        getSingleTrainData("data/train/ham/"+i+".txt",-1);
    }
    for (int i=1; i<=spamLINES; i++) {
        System.out.println("spam Get"+i);
        getSingleTrainData("data/train/spam/"+i+".txt",1);
    }
}
```

### 6.Predict.java：预测
Predict.java代码很少，都写在main函数里了。Main函数中先定义了一个存放预测结果的数组result[]，然后载入模型，目前一共有11个模型，是不同训练集不同训练方法的历史版本，v11是一个使用了weka的J48算法学习得到的模型。

```
Classifier m_model;
ObjectInputStream input = 
new ObjectInputStream(newFileInputStream("v11.model"));
m_model = (Classifier) input.readObject();
input.close();
```

然后就是读取测试文件，进行预测。每次取一条测试数据，解析该字符串，将每个特征的值存到一个features数组，值得注意的是features数组要给最后的类别属性留一个位置，然后将这个features加到一个Instance对象中，然后设置这个instance对象各列的特征名（和之前写arff文件是一样的），利用m_model.distributionForInstance对该instance做预测，预测结果存到一个predictionDistribution数组中，这个数组的大小和类别个数相同，这里只有两类，spam和ham，数组中存的值是每个类的可能性，然后我们找可能性最高的那个就是预测结果了。再后面就是一些输出预测文件的代码了，就不放了。

```
BufferedReader br = new BufferedReader(new InputStreamReader(new FileInputStream(filePath)));
int count=0;
for (String line = br.readLine(); line != null; line = br.readLine()) {
    System.out.println("Count"+count);
    double []features=new double[AttrNum+1];
    for (int i=0; i<AttrNum; i++) {
        features[i]=new Double(line.split("\t")[i]);
    }
    Instance ins=new Instance(1,features);
    ins.setDataset(getAttribute.s_datasetHeader);
    try {
        double[] predictionDistribution = m_model.distributionForInstance(ins);
        if (predictionDistribution[0]>predictionDistribution[1])
            result[count]=1;
        else
            result[count]=-1;
        count++;
    } catch (Exception e) {
        e.printStackTrace();
    }
}
br.close();
```




