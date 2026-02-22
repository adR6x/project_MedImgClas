#delimit ;
** Set working directory to the main folder;
cd "C:\Users\anubh\OneDrive - Duke University\duke_courses\3_sem\675_deep_learning\project_MedImgClas";

local dofilename "fig_perf_vit";
local save_dir "_sandbox/Anubhav/stata_workspace/final_project_figures";
local data_dir "_sandbox/Anubhav/_pretrained/251204YMD_10epoch";

local vit_model_1 "vb";
local vit_model_2 "va";
local vit_model_3 "vamo";
local vit_model_4 "vama";
local vit_model_5 "vamoma";

forvalues i = 1/5 {;
	if `i' == 1 {;
		import delimited using "`data_dir'/`vit_model_`i''_eval.txt", clear;
		rename (train_loss test_loss auroc aupr f1) =_`vit_model_`i''_cont;
		tempfile combined_data;
		save `combined_data', replace;
	};
	else {;
		import delimited using "`data_dir'/`vit_model_`i''_eval.txt", clear;
		rename (train_loss test_loss auroc aupr f1) =_`vit_model_`i''_cont;
		merge 1:1 iter using `combined_data';
		assert _merge==3;
		drop _merge;
		
		save `combined_data', replace;
	};
};

gen epoch_cont = iter/866, after(iter);
gen epoch = round(epoch_cont,1), after(iter);
* egen epoch_breaks = cut(epoch_cont), group(11);
* bys epoch_breaks: egen epoch = mean(epoch_cont);

** Missing value in auroc;
ds auroc*;
foreach i in `r(varlist)'{;
	replace `i' = "" if `i' == "nan";
};
return list;
destring `r(varlist)', replace;

** Contineous to per epoch statistics;
ds iter epoch*, not;
foreach i in `r(varlist)'{;
	local new_var_name = regexr("`i'", "_cont","");
	bys epoch: egen `new_var_name' = mean(`i');
	order `new_var_name', before(`i');
};

local measures aupr auroc f1;

foreach measure in `measures'{;

	graph twoway (line `measure'_`vit_model_1' epoch, lc(black*.3)) 	
				(line `measure'_`vit_model_2' epoch, lc("38 67 120"))
				(line `measure'_`vit_model_3' epoch, lc("orange"))
				(line `measure'_`vit_model_4' epoch, lc("green"))
				,
				name(vit_`measure', replace)
                ytitle("`=strupper("`measure'")' Value")
                xtitle("Epoch")
                leg(pos(6) order(1 "ViT, BCE" 2 "ViT, ASL" 3 "ViT, ASL,MoEx" 4 "ViT, ASL,ManiFold") rows(2) size(small) symxsize(*.5))
				xsize(6) ysize(6)
				;
graph export `save_dir'/fig_perf_vit_`measure'.png, as(png) name(vit_`measure') replace;
	
};

