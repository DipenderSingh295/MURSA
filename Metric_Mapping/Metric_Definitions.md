## Metric definitions

The following tables preserve the benchmark field descriptions supplied for this replication package. They document the original measurement vocabulary, not a claim that every listed field is retained or assigned a risk direction. The final metric manifest is the authoritative record of which fields enter MURSA's risk scores or neighbourhood graphs. Definitions and exact column names should be checked against the distributed data and original measurement documentation. The supplied JIRA list may not enumerate all 65 reported fields. Complete any missing entries from the actual headers and metric documentation rather than inventing them.

#### ReLink Dataset Metrics

| Abbreviation | Description |
|---|---|
| AvgCyclomatic | Average Cyclomatic Complexity |
| AvgCyclomaticModified | Average Modified Cyclomatic Complexity |
| AvgCyclomaticStrict | Average Strict Cyclomatic Complexity |
| AvgEssential | Average Essential Complexity |
| AvgLine | Average Lines |
| AvgLineBlank | Average Blank Lines |
| AvgLineCode | Average Code Lines |
| AvgLineComment | Average Comment Lines |
| CountLine | Number of Lines |
| CountLineBlank | Number of Blank Lines |
| CountLineCode | Number of Code Lines |
| CountLineCodeDecl | Number of Declarative Code Lines |
| CountLineCodeExe | Number of Executable Code Lines |
| CountLineComment | Number of Comment Lines |
| CountSemicolon | Number of Semicolons |
| CountStmt | Number of Statements |
| CountStmtDecl | Number of Declarative Statements |
| CountStmtExe | Number of Executable Statements |
| MaxCyclomatic | Maximum Cyclomatic Complexity of all nested functions |
| MaxCyclomaticModified | Maximum Modified Cyclomatic Complexity of all nested functions |
| MaxCyclomaticStrict | Maximum Strict Cyclomatic Complexity of all nested functions |
| RatioCommentToCode | Ratio of Comment Lines to Code Lines |
| SumCyclomatic | Sum of Cyclomatic Complexity of all nested functions |
| SumCyclomaticModified | Sum of Modified Cyclomatic Complexity of all nested functions |
| SumCyclomaticStrict | Sum of Strict Cyclomatic Complexity of all nested functions |
| SumEssential | Sum of Essential Complexity of all nested functions |

#### AEEEM Dataset Metrics

The original field dictionary includes historical defect-count fields. The supplied experimental runner excludes non-target fields whose names reveal bug, defect, fault, fix, issue or similar information. The five `numberOf...BugsFoundUntil` fields below are documented for provenance, not as permissible MURSA risk inputs.

| Abbreviation | Description |
|---|---|
| ck_oo_wmc | Weighted method count |
| ck_oo_dit | Depth of inheritance tree |
| ck_oo_rfc | Response for class |
| ck_oo_noc | Number of children |
| ck_oo_cbo | Coupling between objects |
| ck_oo_lcom | Lack of cohesion in methods |
| ck_oo_fanin | Number of other classes that reference the class |
| ck_oo_fanout | Number of other classes referenced by the class |
| ck_oo_noa | Number of attributes |
| ck_oo_nopa | Number of public attributes |
| ck_oo_nopra | Number of private attributes |
| ck_oo_noai | Number of attributes inherited |
| ck_oo_loc | Number of lines of code |
| ck_oo_nom | Number of methods |
| ck_oo_nopm | Number of public methods |
| ck_oo_noprm | Number of private methods |
| ck_oo_nomt | Number of methods inherited |
| WCHU_wmc | Weighted churn of weighted method count |
| WCHU_dit | Weighted churn of depth of inheritance tree |
| WCHU_rfc | Weighted churn of response for class |
| WCHU_noc | Weighted churn of number of children |
| WCHU_cbo | Weighted churn of coupling between objects |
| WCHU_lcom | Weighted churn of lack of cohesion in methods |
| WCHU_fanin | Weighted churn of number of other classes that reference the class |
| WCHU_fanout | Weighted churn of number of other classes referenced by the class |
| WCHU_noa | Weighted churn of number of attributes |
| WCHU_nopa | Weighted churn of number of public attributes |
| WCHU_nopra | Weighted churn of number of private attributes |
| WCHU_noai | Weighted churn of number of attributes inherited |
| WCHU_loc | Weighted churn of number of lines of code |
| WCHU_nom | Weighted churn of number of methods |
| WCHU_nopm | Weighted churn of number of public methods |
| WCHU_noprm | Weighted churn of number of private methods |
| WCHU_nomt | Weighted churn of number of methods inherited |
| LDHH_wmc | Linear decayed history entropy of weighted method count |
| LDHH_dit | Linear decayed history entropy of depth of inheritance tree |
| LDHH_rfc | Linear decayed history entropy of response for class |
| LDHH_noc | Linear decayed history entropy of number of children |
| LDHH_cbo | Linear decayed history entropy of coupling between objects |
| LDHH_lcom | Linear decayed history entropy of lack of cohesion in methods |
| LDHH_fanin | Linear decayed history entropy of number of other classes that reference the class |
| LDHH_fanout | Linear decayed history entropy of number of other classes referenced by the class |
| LDHH_noa | Linear decayed history entropy of number of attributes |
| LDHH_nopa | Linear decayed history entropy of number of public attributes |
| LDHH_nopra | Linear decayed history entropy of number of private attributes |
| LDHH_noai | Linear decayed history entropy of number of attributes inherited |
| LDHH_loc | Linear decayed history entropy of number of lines of code |
| LDHH_nom | Linear decayed history entropy of number of methods |
| LDHH_nopm | Linear decayed history entropy of number of public methods |
| LDHH_noprm | Linear decayed history entropy of number of private methods |
| LDHH_nomt | Linear decayed history entropy of number of methods inherited |
| CvsEntropy | Entropy of CVS change log |
| CvsWEntropy | Weighted Entropy of CVS change log |
| CvsLogEntropy | Logarithmic Entropy of CVS change log |
| CvsExpEntropy | Exponential Entropy of CVS change log |
| CvsLinEntropy | Linear Entropy of CVS change log |
| numberOfNonTrivialBugsFoundUntil | Number of non-trivial bugs found until the corresponding fix |
| numberOfCriticalBugsFoundUntil | Number of critical bugs found until the corresponding fix |
| numberOfHighPriorityBugsFoundUntil | Number of high priority bugs found until the corresponding fix |
| numberOfMajorBugsFoundUntil | Number of major bugs found until the corresponding fix |
| numberOfBugsFoundUntil | Number of bugs found until the corresponding fix |

#### JIRA Dataset Metrics

| Abbreviation | Description |
|---|---|
| AvgCyclomatic | Average cyclomatic complexity for all nested functions or methods |
| SumCyclomatic | Sum of cyclomatic complexity of all nested functions or methods |
| AvgCyclomaticModified | Average modified cyclomatic complexity for all nested functions or methods |
| SumCyclomaticModified | Sum of modified cyclomatic complexity of all nested functions |
| AvgCyclomaticStrict | Average strict cyclomatic complexity for all nested functions or methods |
| SumCyclomaticStrict | Sum of strict cyclomatic complexity of all nested functions or methods |
| AvgEssential | Average essential complexity for all nested functions or methods |
| SumEssential | Sum of essential complexity for all nested functions or methods |
| AvgLine | Average number of lines for all nested functions or methods |
| AvgLineBlank | Average number of blank lines for all nested functions or methods |
| AvgLineCode | Average number of lines containing source code for all nested functions |
| AvgLineComment | Average number of comment lines for all nested functions or methods |
| CountClassBase | Number of immediate base classes |
| CountClassCoupled | Number of other classes coupled to |
| CountClassDerived | Number of immediate subclasses |
| MaxInheritanceTree | Maximum depth of class in inheritance tree |
| PercentLackOfCohesion | 100% minus the average cohesion for package entities |
| CountDeclClass | Number of classes |
| CountDeclClassMethod | Number of class methods |
| CountDeclClassVariable | Number of class variables |
| CountDeclFunction | Number of functions |
| CountDeclInstanceMethod | Number of instance methods |
| CountDeclInstanceVariable | Number of instance variables |
| CountDeclMethod | Number of local non-inherited methods |
| CountDeclMethodDefault | Number of local default methods |
| CountDeclMethodPrivate | Number of local non-inherited private methods |
| CountDeclMethodProtected | Number of local protected methods |
| CountDeclMethodPublic | Number of local non-inherited public methods |
| CountLine | Number of physical lines |
| CountLineBlank | Number of blank lines |
| CountLineCode | Number of lines containing source code |
| CountLineCodeDecl | Number of lines containing declarative source code |
| CountLineCodeExe | Number of lines containing executable source code |
| CountLineComment | Number of lines containing comment |
| CountSemicolon | Number of semicolons |
| CountStmt | Number of statements |
| CountStmtDecl | Number of declarative statements |
| CountStmtExe | Number of executable statements |
| MaxCyclomatic | Maximum cyclomatic complexity of all nested functions or methods |
| MaxCyclomaticModified | Maximum modified cyclomatic complexity of nested functions or methods |
| MaxCyclomaticStrict | Maximum strict cyclomatic complexity of nested functions or methods |
| RatioCommentToCode | Ratio of comment lines to code lines |
| CountInput_Min | Minimum number of calling subprograms plus global variables read |
| CountInput_Mean | Mean number of calling subprograms plus global variables read |
| CountInput_Max | Maximum number of calling subprograms plus global variables read |
| CountOutput_Min | Minimum number of called subprograms plus global variables set |
| CountOutput_Mean | Mean number of called subprograms plus global variables set |
| CountOutput_Max | Maximum number of called subprograms plus global variables set |
| CountPath_Min | Minimum number of unique paths through a body of code |
| CountPath_Mean | Mean number of unique paths through a body of code |
| CountPath_Max | Maximum number of unique paths through a body of code |
| MaxNesting_Min | Minimum of maximum nesting level of control constructs in the function |
| MaxNesting_Mean | Mean of maximum nesting level of control constructs in the function |
| MaxNesting_Max | Maximum of maximum nesting level of control constructs in the function |
| COMM | Number of Git commits |
| ADDED_LINES | Normalized number of lines added to the module |
| DEL_LINES | Normalized number of lines deleted from the module |
| ADEV | Number of active developers |
| DDEV | Number of distinct developers |
| MINOR_COMMIT | Developers contributing less than 5% of total code changes |
| MINOR_LINE | Developers contributing less than 5% of total LOC |
| MAJOR_COMMIT | Developers contributing more than 5% of total code changes |
| MAJOR_LINES | Developers contributing more than 5% of total LOC |
| OWN_COMMIT | Proportion of code changes by top contributor |
| OWN_LINE | Proportion of lines of code by top contributor |

#### PROMISE Dataset Metrics

The supplied dictionary contains 21 named entries, whereas Table I of the manuscript reports 20 metrics. The list is retained here for provenance. The exact raw-file headers and retained metric manifest must establish which entries correspond to the 20 measurements before release.

| Abbreviation | Description |
|---|---|
| WMC | Weighted Methods per Class |
| DIT | Depth of Inheritance Tree |
| NOC | Number of Children |
| CBO | Coupling Between Object Classes |
| RFC | Response for a Class |
| LCOM | Lack of Cohesion in Methods |
| CA | Afferent Couplings |
| CE | Efferent Couplings |
| NPM | Number of Public Methods |
| LCOM3 | Lack of Cohesion in Methods variant |
| LOC | Lines of Code |
| DAM | Data Access Metric |
| MOA | Measure of Aggregation |
| MFA | Measure of Functional Abstraction |
| CAM | Cohesion Among Methods of a Class |
| IC | Inheritance Coupling |
| CBM | Coupling Between Methods |
| AMC | Average Method Complexity |
| CC | McCabe’s Cyclomatic Complexity |
| MAX_CC | Maximum Value of CC Among Methods in the Class |
| AVG_CC | Average Arithmetic Mean CC of Methods in the Class |

