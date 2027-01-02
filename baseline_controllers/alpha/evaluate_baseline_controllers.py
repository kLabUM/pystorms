"""
# install pystorms from the current directory (this should be commented out in final version once pystorms source code isn't changing all the time)
import subprocess
import sys
subprocess.check_call([sys.executable, '-m', 'pip', 'uninstall', '-y', 'pystorms'])
subprocess.check_call([sys.executable, '-m', 'pip', 'cache', 'purge'])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '.'])
"""

import pystorms  # this will be the first line of the program when dev is done
import copy
import pyswmm
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import dill as pickle
import datetime
import os
import swmmio

np.set_printoptions(precision=3, suppress=True)

# ALPHA
# options are: 'equal-filling' and 'constant-flow' (or 'uncontrolled') or 'structural'
evaluating = "constant-flow"
verbose = True
version = "2"  # options are "1" and "2"
level = "1"  # options are "1" , "2", and "3"
plot = True  # plot True significantly increases the memory usage.
# set the working directory to the directory of this script
os.chdir(os.path.dirname(os.path.abspath(__file__)))
print(os.getcwd())
# set the random seed
rand_seed = 42
np.random.seed(rand_seed)

print("evaluating ", evaluating, " for alpha scenario")

tuning_values = np.arange(-0.05, 0.25, 0.01)
tuning_values = np.round(tuning_values, 2)

# for dev or plotting - single value
tuning_values = [0.0]

if evaluating == "constant-flow" or evaluating == "equal-filling":
    folder_path = str("./v" + version + "/lev" + level + "/results")
elif evaluating == "uncontrolled" or evaluating == "structural":
    folder_path = str("./v" + version + "/results")

if not os.path.exists(folder_path):
    os.makedirs(folder_path)


for parameter in tuning_values:
    if evaluating == "constant-flow":
        optimal_constant_flows = np.loadtxt(
            str("./v" + version + "/optimal_constant_flows.txt")
        )
    elif evaluating == "structural":
        # optimal_constant_flows = np.array([1.0,1.0,1.0,1.0,1.0,0.15,0.6,0.5,0.5,0.65])
        optimal_constant_flows = np.loadtxt(
            str("./v" + version + "/optimal_constant_flows.txt")
        )
        optimal_constant_flows[0:5] = (
            1.0  # orifices are fully open, weirs are set to the optimal percentage
        )
    elif evaluating == "equal-filling":
        optimal_constant_flows = np.loadtxt(str("./v" + version + "/optimal_efd.txt"))[
            :-1
        ]
        optimal_efd_params = np.loadtxt(str("./v" + version + "/optimal_efd.txt"))[-1]
    elif evaluating == "uncontrolled":
        optimal_constant_flows = np.ones(10)

    print("tuning value: ", parameter)
    optimal_constant_flows = optimal_constant_flows * (1 + parameter)

    # alpha is in imperial units of feet and cubic feet per second
    cfs2cms = 35.315
    ft2meters = 3.281
    env = pystorms.scenarios.alpha(version=version, level=level)

    env.env.sim.start()
    done = False
    last_eval = env.env.sim.start_time - datetime.timedelta(hours=1)
    last_read = env.env.sim.start_time - datetime.timedelta(hours=1)
    start_time = env.env.sim.start_time
    # u_open_pct = constant_flows
    # make u_open_pct a deep copy of constant_flows (constant_flows should not change)
    u_open_pct = copy.deepcopy(optimal_constant_flows)

    states = pd.DataFrame(columns=env.config["states"])
    actions = pd.DataFrame(columns=env.config["action_space"])
    # indices of actions that are orifices (contain "Or")
    orifice_indices = [
        i
        for i in range(len(env.config["action_space"]))
        if "Or" in env.config["action_space"][i]
    ]

    # print(env.env.actuator_schedule)
    # print(env.env.sensor_schedule)

    max_depths_array = np.array([])  # for all states, not just the regulators
    for state in env.config["states"]:
        if "depthN" in state[1]:
            node_id = state[0]
            max_depths_array = np.append(
                max_depths_array, pyswmm.Nodes(env.env.sim)[node_id].full_depth
            )

    max_depths = dict()
    for state in env.config["states"]:
        if "depthN" in state[1]:
            node_id = state[0]
            max_depths[node_id] = pyswmm.Nodes(env.env.sim)[node_id].full_depth

    """
    # grab some metadata for the control algorithm
    max_depths = dict()
    for idx in range(1,6):
        regulator_id = "R" + str(idx)
        max_depths[regulator_id] = pyswmm.Nodes(env.env.sim)[regulator_id].full_depth
    #print(max_depths)
    """

    model = swmmio.Model(env.config["swmm_input"])
    # print(model.inp.orifices)
    orifice_areas = dict()
    for ori in model.inp.orifices.index.tolist():
        # Geom1 is the diameter of the orifice
        orifice_areas[ori] = np.pi * (model.inp.xsections.loc[ori, "Geom1"] / 2) ** 2

    # per the EPA-SWMM user manual volume ii hydraulics, orifices (section 6.2, page 107) - https://nepis.epa.gov/Exe/ZyPDF.cgi/P100S9AS.PDF?Dockey=P100S9AS.PDF
    # all orifices in alpha are "bottom"
    Cd = 0.65  # same for all
    g = 32.2  # ft / s^2 (imperial units)
    # the expression for discharge is found using Torricelli's equation: Q = Cd * (Ao*open_pct) sqrt(2*g*H_e)

    while not done:
        # take control actions?
        if env.env.sim.current_time.minute % 5 == 0 and (
            env.env.sim.current_time > last_eval + datetime.timedelta(minutes=2)
        ):
            last_eval = env.env.sim.current_time
            state = env.state(level=level)

            # iterate over the action space entries containing "Or" (orifices)
            for idx in orifice_indices:
                orifice_id = env.config["action_space"][idx]
                # the area of the orifice is the area of the circle
                Ao = orifice_areas[orifice_id]
                # Q = Cd * Ao * sqrt(2*g*H_e)
                Q_desired = optimal_constant_flows[idx]
                # regulator depth
                # find the index of "R" + idx in the states
                regulator_id = "R" + orifice_id[2:]
                # find the index of the entry in the states which contains the regulator_id
                regulator_idx = [
                    i
                    for i in range(len(env.config["states"]))
                    if regulator_id in env.config["states"][i]
                ][0]

                # assume linear scaling with opening percentage
                if state[regulator_idx] > 0:
                    u_open_pct[idx] = Q_desired / (
                        Cd * Ao * np.sqrt(2 * g * state[regulator_idx])
                    )
                else:
                    u_open_pct[idx] = 1.0
                if np.isnan(u_open_pct[idx]):
                    print("nan value for u_open_pct")
                if u_open_pct[idx] > 1.0:
                    u_open_pct[idx] = 1.0
                elif u_open_pct[idx] < 0.0:
                    u_open_pct[idx] = 0.0

            filling_degrees = []
            for idx in orifice_indices:
                orifice_id = env.config["action_space"][idx]
                regulator_id = "R" + orifice_id[2:]
                max_depth = max_depths[regulator_id]

                # find the index of the entry in the states which contains the regulator_id
                regulator_idx = [
                    i
                    for i in range(len(env.config["states"]))
                    if regulator_id in env.config["states"][i]
                ][0]
                flooding_filling_degree = state[regulator_idx] / max_depth
                # filling_degrees.append(state[regulator_idx] / max_depth)

                # try filling degree as approach to cso rather than flooding
                weir_id = "W" + orifice_id[2:]
                # inlet offset of the weir from the regulator junction is listed as crest height
                weir_offset = model.inp.weirs.loc[weir_id, "CrestHeight"]
                # weir height is the open space above the crest. the current height of the weir will be (1-open percentage)*weir height
                # geom1 is the height for a rectangular open weir
                weir_height = model.inp.xsections.loc[weir_id, "Geom1"]
                weir_current_height = (
                    1 - u_open_pct[5 + idx]
                ) * weir_height  # check this line
                depth_to_cso = weir_offset + weir_current_height
                cso_filling_degree = state[regulator_idx] / depth_to_cso
                filling_degrees.append(state[regulator_idx] / depth_to_cso)

            filling_degrees = np.array(filling_degrees)
            filling_degree_avg = np.mean(filling_degrees)

            if evaluating == "constant-flow":
                pass
                # done = env.step(u_open_pct.flatten(),level=level)
            elif evaluating == "equal-filling":
                for idx in orifice_indices:
                    this_fd = filling_degrees[idx]
                    u_open_pct[idx] += optimal_efd_params * (
                        this_fd - filling_degree_avg
                    )

                for i in range(len(u_open_pct)):
                    if u_open_pct[i] > 1.0:
                        u_open_pct[i] = 1.0
                    elif u_open_pct[i] < 0.0:
                        u_open_pct[i] = 0.0

            elif evaluating == "structural":
                u_open_pct[0:5] = 1.0  # all orifices open
            elif evaluating == "uncontrolled":
                u_open_pct = np.ones(10)

            else:
                print("error. control scenario not recongized.")
                done = True
        if (
            (not done)
            and verbose
            and env.env.sim.current_time.minute == 0
            and env.env.sim.current_time.hour % 1 == 0
        ):
            u_print = u_open_pct.flatten()
            y_measured = env.state().reshape(-1, 1)
            # print the names of the states and their current values side-by-side
            print("state, value")
            for idx in range(len(env.config["states"])):
                print(env.config["states"][idx], y_measured[idx])
            print("actuator, setting")
            for idx in range(len(env.config["action_space"])):
                print(env.config["action_space"][idx], u_print[idx])

            print("current time, end time")
            print(env.env.sim.current_time, env.env.sim.end_time)
            print("\n")

        if (
            (not done)
            and (env.env.sim.current_time > last_read + datetime.timedelta(minutes=1))
            and plot
        ):  # log data
            last_read = env.env.sim.current_time
            state = env.state().reshape(1, len(env.config["states"]))
            current_state = pd.DataFrame(
                data=state,
                columns=env.config["states"],
                index=[env.env.sim.current_time],
            )
            states = pd.concat((states, current_state))
            action = u_open_pct.reshape(1, len(env.config["action_space"]))
            current_actions = pd.DataFrame(
                data=action,
                columns=env.config["action_space"],
                index=[env.env.sim.current_time],
            )
            actions = pd.concat((actions, current_actions))

        if (
            not done
        ) and env.env.sim.current_time > env.env.sim.end_time - datetime.timedelta(
            hours=1
        ):
            node_indices = [
                i
                for i in range(len(env.config["states"]))
                if "depthN" in env.config["states"][i][1]
            ]
            final_depths = env.state()[node_indices]

        done = env.step(u_open_pct.flatten(), level=level)

    perf = sum(env.data_log["performance_measure"])
    print("cost:")
    print("{:.4e}".format(perf))
    print("flooding")
    for key, value in env.data_log["flooding"].items():
        # flooded nodes
        if sum(value) > 0:
            print(key, sum(value))
    print("CSO")
    for key, value in env.data_log["flow"].items():
        # CSO
        if sum(value) > 0:
            print(key, sum(value))

    # round final_depths to 2 decimal places
    final_depths = np.round(final_depths, 2)
    # calcuate the final filling degrees of all measured depths
    final_filling_degrees = np.round(final_depths / max_depths_array, 2)
    # save the cost and ending filling degree to a csv
    perf_summary = pd.DataFrame(
        data={
            "cost": perf,
            "final_depths": final_depths,
            "final_filling": final_filling_degrees,
        }
    )
    if evaluating == "uncontrolled" or evaluating == "structural":
        perf_summary.to_csv(str(folder_path + "/costs_" + evaluating + ".csv"))
    else:
        perf_summary.to_csv(
            str(folder_path + "/costs_" + evaluating + "_a=" + str(parameter) + ".csv")
        )

    if plot:
        # if there are any na values in states or weir_heads32, linearly interpolate over them
        states = states.astype(float).interpolate(method="time", axis="index")
        # weir_heads32.interpolate(method='time',axis='index',inplace=True)
        actions = actions.astype(float).interpolate(method="time", axis="index")

        plots_high = max(len(env.config["action_space"]), len(env.config["states"]))
        fig, axes = plt.subplots(plots_high, 2, figsize=(10, 2 * plots_high))

        axes[0, 0].set_title("actions")
        axes[0, 1].set_title("states")
        # plot the actions
        for idx in range(len(env.config["action_space"])):
            # axes[idx,0].plot(weir_heads32.iloc[:,idx])
            # axes[idx,0].set_ylabel("(weir head [ft])^(3/2)")
            axes[idx, 0].plot(actions.iloc[:, idx])
            axes[idx, 0].set_ylabel("fraction open")
            if idx == len(env.config["action_space"]) - 1:
                axes[idx, 0].set_xlabel("time")
                # plot only the first, middle, and last x-ticks
                xticks = axes[idx, 0].get_xticks()
                xticks = [xticks[0], xticks[int(len(xticks) / 2)], xticks[-1]]
                axes[idx, 0].set_xticks(xticks)
            if idx != len(env.config["action_space"]) - 1:  # not the last row
                axes[idx, 0].set_xticklabels([])
            axes[idx, 0].annotate(
                str(env.config["action_space"][idx]),
                xy=(0.5, 0.8),
                xycoords="axes fraction",
                ha="center",
                va="center",
                fontsize="xx-large",
            )

        # plot the states
        for idx in range(len(env.config["states"])):
            axes[idx, 1].plot(states.iloc[:, idx])
            try:
                axes[idx, 1].axhline(
                    y=max_depths[env.config["states"][idx][0]],
                    color="r",
                    linestyle="--",
                )
            except:
                pass

            if idx == len(env.config["states"]) - 1:
                axes[idx, 1].set_xlabel("time")
                axes[idx, 1].annotate(
                    str(env.config["states"][idx]),
                    xy=(0.5, 0.4),
                    xycoords="axes fraction",
                    ha="center",
                    va="center",
                    fontsize="xx-large",
                )

                # plot only the first, middle, and last x-ticks
                xticks = axes[idx, 1].get_xticks()
                xticks = [xticks[0], xticks[int(len(xticks) / 2)], xticks[-1]]
                axes[idx, 1].set_xticks(xticks)

            if idx != len(env.config["states"]) - 1:
                axes[idx, 1].set_xticklabels([])
                axes[idx, 1].annotate(
                    str(env.config["states"][idx]),
                    xy=(0.5, 0.8),
                    xycoords="axes fraction",
                    ha="center",
                    va="center",
                    fontsize="xx-large",
                )

        plt.tight_layout()
        if evaluating == "uncontrolled" or evaluating == "structural":
            plt.savefig(
                str(folder_path + "/evaluate_" + str(evaluating) + ".png"), dpi=450
            )
            plt.savefig(
                str(folder_path + "/evaluate_" + str(evaluating) + ".svg"), dpi=450
            )
        else:
            plt.savefig(
                str(
                    folder_path
                    + "/evaluate_"
                    + str(evaluating)
                    + "_param="
                    + str(parameter)
                    + ".png"
                ),
                dpi=450,
            )
            plt.savefig(
                str(
                    folder_path
                    + "/evaluate_"
                    + str(evaluating)
                    + "_param="
                    + str(parameter)
                    + ".svg"
                ),
                dpi=450,
            )
        # plt.show()
        plt.close("all")

        states = states.resample("5min").mean()
        actions = actions.resample("5min").mean()

        if evaluating == "uncontrolled" or evaluating == "structural":
            states.to_csv(str(folder_path + "/states_" + str(evaluating) + ".csv"))
            actions.to_csv(str(folder_path + "/actions_" + str(evaluating) + ".csv"))
            # and the data log
            with open(f"./v{version}/results/{evaluating}_data_log.pkl", "wb") as f:
                pickle.dump(env.data_log, f)
        else:
            # save the flows and depths
            states.to_csv(
                str(
                    folder_path
                    + "/states_"
                    + str(evaluating)
                    + "_param="
                    + str(parameter)
                    + ".csv"
                )
            )
            actions.to_csv(
                str(
                    folder_path
                    + "/actions_"
                    + str(evaluating)
                    + "_param="
                    + str(parameter)
                    + ".csv"
                )
            )
            # and the data log
            with open(
                f"./v{version}/lev{level}/results/{str(evaluating + '_param=' + str(parameter))}_data_log.pkl",
                "wb",
            ) as f:
                pickle.dump(env.data_log, f)
