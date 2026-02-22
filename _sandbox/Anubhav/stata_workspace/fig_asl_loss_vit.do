#delimit ;
** Set working directory to the main folder;
cd "C:\Users\anubh\OneDrive - Duke University\duke_courses\3_sem\675_deep_learning\project_MedImgClas";

local dofilename "fig_asl_loss_vit";
local save_dir "_sandbox/Anubhav/stata_workspace/final_project_figures";
local data_dir "_sandbox/Anubhav/_pretrained/251204YMD_10epoch";

local vit_model_1 "vb";
local vit_model_2 "va";
local vit_model_3 "vamo";
local vit_model_4 "vama";
local vit_model_5 "vamoma";

forvalues i = 2/5 {;
	if `i' == 2 {;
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

graph twoway 	(line train_loss_`vit_model_2' epoch, lc("38 67 120"))
				(line train_loss_`vit_model_3' epoch, lc("orange"))
				(line train_loss_`vit_model_4' epoch, lc("green"))
				(line test_loss_`vit_model_2' epoch, lc("38 67 120") lpattern(dash))
				(line test_loss_`vit_model_3' epoch, lc("orange") lpattern(dash))
				(line test_loss_`vit_model_4' epoch, lc("green") lpattern(dash)),
				text(0.084 1 "Test" 0.068 1 "Train") 
				name(`dofilename', replace)
                ytitle("ASL Loss")
                xtitle("Epoch")
                leg(pos(6) order(1 "ViT, ASL" 2 "ViT, ASL,MoEx" 3 "ViT, ASL,ManiFold") rows(1) size(small) symxsize(*.5))
				xsize(6) ysize(6)
				;
graph export `save_dir'/`dofilename'.png, as(png) name(`dofilename') replace;
