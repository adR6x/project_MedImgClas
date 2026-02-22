#delimit ;
** Set working directory to the main folder
cd "C:\Users\anubh\OneDrive - Duke University\duke_courses\3_sem\675_deep_learning\project_MedImgClas";

local dofilename "fig_asl_loss_cnn";
local save_dir "_sandbox/Anubhav/stata_workspace/final_project_figures";

local cnn_model_1 "baseline_cv";
local cnn_model_2 "asl_cv";
local cnn_model_3 "moex_asl_cv";
local cnn_model_4 "manifold_asl_cv";

forvalues i = 1/4 {;
	if `i' == 1 {;
		import delimited "`cnn_model_`i''/loss_history.csv", clear;
		rename loss `cnn_model_`i''_loss;
		tempfile combined_data;
		save `combined_data', replace;
	};
	else {;
		import delimited "`cnn_model_`i''/loss_history.csv", clear;
		rename loss `cnn_model_`i''_loss;
		merge 1:1 epoch using `combined_data';
		assert _merge==3;
		drop _merge;
		
		save `combined_data', replace;
	};
};

graph twoway 	/*(line `cnn_model_1'_loss epoch, lc("black"))*/
				(line `cnn_model_2'_loss epoch, lc("38 67 120"))
				(line `cnn_model_3'_loss epoch, lc("orange"))
				(line `cnn_model_4'_loss epoch, lc("green"))
				,
				name(`dofilename', replace)
                ytitle("ASL Loss")
                xtitle("Epoch")
                leg(pos(6) order(1 "CNN, ASL" 2 "CNN, ASL,MoEx" 3 "CNN, ASL,ManiFold" ) rows(1) size(small) symxsize(*.5))
				xsize(6) ysize(6)
				;
graph export `save_dir'/`dofilename'.png, as(png) name(`dofilename') replace;
