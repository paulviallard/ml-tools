import os
import re
import time
import itertools
import argparse
import configparser
import subprocess
import logging
import glob
import json

# Useful packages in the .ini files
try:
    import numpy as np
except ImportError:
    pass
import math

###############################################################################


def get_job_string(run_id_list):
    # We compress the consecutive run_id into ranges, to build a string
    # usable with run.py's --job option (e.g. "1,3,5:8")
    run_id_list = sorted(run_id_list)

    # We split the run_id into (start, end) ranges of consecutive values
    range_list = []
    for run_id in run_id_list:
        if(len(range_list) > 0 and run_id == range_list[-1][1]+1):
            range_list[-1][1] = run_id
        else:
            range_list.append([run_id, run_id])

    # We turn each range into a string: a single run_id, or "start:end"
    str_list = []
    for start, end in range_list:
        if(start == end):
            str_list.append(str(start))
        else:
            str_list.append(f"{start}:{end}")
    return ",".join(str_list)


def get_sorted_run_name_list(run_name_set):
    # We sort the run names by run_id (i.e., the number at the end of the name)
    return sorted(run_name_set, key=lambda x: int(x.split('_')[-1]))


###############################################################################


class LaunchConfig():

    def __init__(self, f, job_id_list):
        # We set the prefix of the job names (useful for slurm ...)
        self.prefix_run_name = "job_{}_".format(int(time.time()))

        # We save the ids of the jobs to execute
        self.job_id_list = job_id_list

        # We create the correspondence between the run_id and the tree_id
        self.tree_dict = {}

        # We read the configuration file (.ini)
        config = configparser.ConfigParser(empty_lines_in_values=False)
        config.read(f)

        # We initialize the root of a tree. A node is organized as follows:
        # 1- Name of the jobs (name of the node)
        # 2- Name of the parent jobs (name of the parent node)
        # 3- "Data" of the job (i.e., hyperparameters, variables, command)
        # 4- Sub-tree containing the jobs that need to be run for every set of
        # hyperparameters
        # 5- Sub-tree containing the jobs that need to be run after the
        # previous sub-tree
        # 6- Flag to run sequentially the jobs of a node
        # 7- Sub-tree containing the jobs that need to be run before the
        # job of the node (for every set of hyperparameters)
        job_tuple = [None, None, None, [], [], False, []]
        self.job_tree = job_tuple

        # We initialize a dict to insert easily in the tree
        job_dict = {None: job_tuple}

        # We initialize the previous node that we have seen
        prog_previous = None

        # For every node of the tree (the sections in the ini file)
        for job_name in config.sections():

            # We remove the space in the sections of the ini file
            job_name_list = job_name.replace(" ", "")
            job_name_list = re.split(r'\s*(\|?->|<-)\s*', job_name_list)

            # If the section can be rewritten as "[someth]"
            if(len(job_name_list) == 1):

                # We initialize the node of the tree with its "data"
                job_tuple = [job_name_list[0], prog_previous,
                             config[job_name], [], [], False, []]

                # We check if we need to run sequentially the jobs
                # and update the flag
                if re.match(r'^!', job_name_list[0]):
                    job_tuple[5] = True

                # We insert the new node in the dict
                job_dict[job_name_list[0]] = job_tuple
                # We insert the new node in the parent node
                job_dict[prog_previous][3].append(job_tuple)

                # We keep this node
                prog_previous = job_name_list[0]

            elif(len(job_name_list) == 3):

                # If the section can be rewriten as "[-> sth]" or "[<- sth]"
                if(job_name_list[0] == ""):
                    # We initialize the node of the tree with its "data"
                    job_tuple = [job_name_list[2], prog_previous,
                                 config[job_name], [], [], False, []]

                    # We check if we need to run sequentially the jobs
                    # and update the flag
                    if re.match(r'^!', job_name_list[2]):
                        job_tuple[5] = True

                    # We insert the new node in the dict
                    job_dict[job_name_list[2]] = job_tuple
                    # We insert the new node in the parent node (the root
                    # has no job, so nothing can be run before it)
                    if(job_name_list[1] == "<-" and prog_previous is not None):
                        job_dict[prog_previous][6].append(job_tuple)
                    else:
                        job_dict[prog_previous][3].append(job_tuple)

                # If the section can be rewriten as "[sth1 |-> sth2]"
                elif(job_name_list[1] == "|->"):
                    # We initialize the node of the tree with its "data"
                    job_tuple = [job_name_list[2], job_name_list[0],
                                 config[job_name], [], [], False, []]

                    # We check if we need to run sequentially the jobs
                    # and update the flag
                    if re.match(r'^!', job_name_list[2]):
                        job_tuple[5] = True

                    # We insert the new node in the dict
                    job_dict[job_name_list[2]] = job_tuple
                    # We insert the new node in the node indicated by "someth1"
                    job_dict[job_name_list[0]][4].append(job_tuple)

                # If the section can be rewriten as "[sth1 -> sth2]" or
                # "[sth1 <- sth2]"
                elif(job_name_list[1] in ["->", "<-"]):
                    # We initialize the node of the tree with its "data"
                    job_tuple = [job_name_list[2], job_name_list[0],
                                 config[job_name], [], [], False, []]

                    # We check if we need to run sequentially the jobs
                    # and update the flag
                    if re.match(r'^!', job_name_list[2]):
                        job_tuple[5] = True

                    # We get the parent node that is associated to "sth1"
                    parent_tuple = job_dict[job_name_list[0]]

                    # If the section is recursive (e.g., "[sth1 -> sth1]"),
                    if(job_name_list[0] == job_name_list[2]):
                        # it has the same subtrees as the first section,
                        # that keeps the name
                        job_tuple[3] = parent_tuple[3]
                        job_tuple[6] = parent_tuple[6]
                    # Otherwise, we insert the new node in the dict
                    else:
                        job_dict[job_name_list[2]] = job_tuple

                    # We insert the new node in the parent node
                    if(job_name_list[1] == "<-"):
                        parent_tuple[6].append(job_tuple)
                    else:
                        parent_tuple[3].append(job_tuple)

                # We keep this node
                prog_previous = job_name_list[2]

    def _get_param_list(self, param_list, known_param):

        # We get the params(, the variables and the command...)
        param_list = dict(param_list)

        # We remove the command
        if("command" in param_list):
            del param_list["command"]
        # We remove the variables
        for key in list(param_list.keys()):
            if(re.match("[$]{[^}]+}", key)):
                del param_list[key]

        # We create a todo list (see below)
        todo_param_list = {}

        # For each params
        for param_name in list(param_list.keys()):

            try:
                # We interpret the param
                known_param_ = dict(known_param)
                known_param_.update({"param_list": param_list})
                exec("param_list['" + param_name + "'] = "
                     + param_list[param_name], globals(), known_param_)

            except (NameError, TypeError):
                # If we cannot interpret the param, we add the param in the
                # todo list
                todo_param_list[param_name] = param_list[param_name]
                del param_list[param_name]
                continue

            # If the param is a dict, we need to transform it in a list of
            # params
            if(isinstance(param_list[param_name], dict)):

                # We get the dict
                param_dict = param_list[param_name]

                # If the elements of the dict are not a list, we create a list
                # with the element
                for key in param_dict:
                    if(not(isinstance(param_dict[key], list))):
                        param_dict[key] = [param_dict[key]]

                # We initialize a list
                param_str_list = []
                # For each combination of params in the dict
                for param in itertools.product(*param_dict.values()):
                    param = dict(zip(param_dict.keys(), param))

                    # We create a string with the params
                    param_str = ""
                    for key in sorted(param.keys()):
                        if(not(isinstance(param[key], str))):
                            param_str += key+"="+str(param[key])+","
                        else:
                            param_str += key+"=\""+str(param[key])+"\","
                    param_str = param_str[:-1]

                    # and we add it to the list
                    param_str_list.append(param_str)

                # We replace the dict by the list
                param_list[param_name] = param_str_list

            # If the parameter type is not a list
            if(not(isinstance(param_list[param_name], list))):
                # We create a list with the element
                param_list[param_name] = [param_list[param_name]]

        return param_list, todo_param_list

    def _get_var_list(self, param_list, known_param, known_var):

        # We get the variables (i.e., the params and the command...)
        var_list = dict(param_list)
        # We remove the params and the command
        for key in list(var_list.keys()):
            if(not(re.match("[$]{[^}]+}", key))):
                del var_list[key]

        # We update the list of variables with the previous ones
        known_var = dict(known_var)
        known_var.update(var_list)
        var_list = known_var

        # We add the params in the variables
        new_known_param = {}
        for param in known_param:
            new_known_param["${"+param+"}"] = str(known_param[param])
        known_var.update(new_known_param)

        # We create one special variable: ${params}
        # ${params} contains a list of params for the run
        var_list["${params}"] = ""
        for arg_name in sorted(list(known_param)):
            var_list["${params}"] += " --{}={}".format(
                arg_name, known_param[arg_name])
        var_list["${params}"] = var_list["${params}"][1:]

        # While the replacements are not stabilized
        terminated = False
        while not(terminated):
            terminated = True
            for var_name in var_list:
                for var_name_replace in var_list:
                    # We replace the name of the variables by their values
                    old_var_list = str(var_list[var_name])
                    var_list[var_name] = var_list[var_name].replace(
                        var_name_replace, var_list[var_name_replace])
                    if(old_var_list != var_list[var_name]):
                        terminated = False

        return var_list

    def _get_command(self, job_tree):
        # We get the command of the current job
        if("command" in job_tree[2]):
            return job_tree[2]["command"]

    def _construct_command(self, command, var_list):
        # For each variable
        for var_name in var_list:
            # We replace the variable by its content in the command
            command = command.replace(var_name, var_list[var_name])
        return command

    def get_tree_id(self, run_id, is_str=False):
        # We get the tree_id of a run_id
        tree_id = self.tree_dict[run_id]
        if(is_str):
            return "-"+"-".join([str(index) for index in tree_id])
        return tree_id

    def get_run_id(self, tree_id, is_str=False):
        # We get the run_id of a tree_id
        if(is_str):
            if(not(tree_id.startswith("-"))):
                raise ValueError("A tree_id must start with -")
            tree_id = tuple([int(index) for index in tree_id[1:].split("-")])
        return self.tree_dict[tree_id]

    def _is_selected(self, run_id, tree_id):
        # We check if the job is in the list
        if(self.job_id_list is None
           or run_id in self.job_id_list
           or tree_id in self.job_id_list):
            return True
        # or if it is below a tree_id of the list
        for i in range(1, len(tree_id)):
            if(tree_id[:i]+("-",) in self.job_id_list):
                return True
        return False

    def run(self):
        # We initialize a run index (useful for slurm, oar ...)
        self.__run_index = 0
        self.tree_dict = {}
        # We run the jobs of the subtrees (the last value of the tree_id is
        # the count of the runs of their node)
        known_tree_id = [0]
        for prog_subtree in self.job_tree[3]:
            self._run(
                prog_subtree, prog_subtree[2], {}, {}, [], known_tree_id)

    def _run(self, job_tree, param_list,
             known_param, known_var, section_before_dependency, known_tree_id):

        # We keep the old parameters to check if there is a problem
        old_param_list = param_list

        # We get the list of the hyperparameters (of a given job)
        param_list, todo_param_list = self._get_param_list(
            param_list, known_param)

        # "{}_before_dependency": the jobs that the {} depends on
        # "{}_after_dependency": the jobs that what comes after the {} depends
        # on
        section_before_dependency = get_sorted_run_name_list(
            section_before_dependency)
        # (a set to add the new jobs quickly, we only sort it when needed)
        section_after_dependency = set(section_before_dependency)

        # For each combination of params
        for param in itertools.product(*param_list.values()):

            # We check if there is still some parameters to interpret
            if(len(todo_param_list) > 0):
                known_param_ = {
                    key: value for key, value in zip(param_list.keys(), param)}
                known_param_["run_id"] = self.__run_index

                # If we cannot interpret some parameters, there is a problem
                if(len(old_param_list) == len(todo_param_list)):
                    s_error = ', '.join(todo_param_list.keys())
                    if(len(todo_param_list) == 1):
                        s_error = "The parameter " + s_error + " is"
                    else:
                        s_error = "The parameters " + s_error + " are"
                    s_error += " not correct"
                    raise RuntimeError(s_error)

                # We update the known parameters before interpreting
                # recursively
                for key in known_param.keys():
                    if key not in known_param_:
                        known_param_[key] = known_param[key]

                # We remove the subtree of type "[sth1 |-> sth2]"
                # (that will be launched in this recursion)
                job_subtree = [
                    job_tree[0], job_tree[1], job_tree[2],
                    job_tree[3], [], job_tree[5], job_tree[6]]

                # We run recursively the algorithm with the interpreted
                # parameters (to run the new loops ...)
                subtree_after_dependency = self._run(
                    job_subtree, todo_param_list, known_param_,
                    known_var, section_before_dependency, known_tree_id)

                # We add the dependencies of the recursion in the set
                section_after_dependency.update(subtree_after_dependency)

                # If we are in sequential mode, the next recursion needs to
                # depend on this one
                if(job_tree[5] is True):
                    section_before_dependency = get_sorted_run_name_list(
                        section_after_dependency)

                continue

            # We increase the run index
            self.__run_index += 1
            # We create a name of this run
            run_name = self.prefix_run_name+str(self.__run_index)

            # We create the tree_id of this run
            known_tree_id[-1] += 1
            tree_id = tuple(known_tree_id)

            # We check if the job is in the list before running the subtrees
            is_selected = self._is_selected(self.__run_index, tree_id)

            # We update our params for a given run
            param_ = dict(known_param)
            param_["run_id"] = self.__run_index
            param_["tree_id"] = "-"+"-".join([str(i) for i in tree_id])
            param_["job_id"] = int(self.prefix_run_name[4:-1])
            param_.update(dict(zip(param_list.keys(), param)))

            # We update the variables for a given run
            var_ = dict(known_var)
            var_.update(self._get_var_list(job_tree[2], param_, var_))

            # We get the command
            command = self._get_command(job_tree)

            # If the command exists
            if(command is not None):
                # We save the correspondence between the run_id and tree_id
                self.tree_dict[self.__run_index] = tree_id
                self.tree_dict[tree_id] = self.__run_index

            # Otherwise, if the command does not exist,
            # we decrease the run index
            else:
                self.__run_index -= 1

            # The subtrees of this run share the count of their tree_id
            child_tree_id = list(tree_id)+[0]

            # This run waits for the dependencies of the section
            run_before_dependency = section_before_dependency

            # For each subtree (of type "[<- sth]" or "[sth1 <- sth2]")
            for job_subtree in job_tree[6]:

                # We run recursively the subtree (and we get the dependency)
                subtree_after_dependency = self._run(
                    job_subtree, job_subtree[2], param_,
                    var_, section_before_dependency, child_tree_id)

                # We add the new dependencies in the set
                section_after_dependency.update(subtree_after_dependency)
                # and this run also waits for them
                run_before_dependency = get_sorted_run_name_list(
                    set(run_before_dependency).union(subtree_after_dependency))

            # If the command exists
            if(command is not None):
                # We interpret the command (with the variables)
                command = self._construct_command(command, var_)

                # We run the command if the job id is in the list
                if(is_selected):
                    self._run_command(
                        command, run_name, run_before_dependency,
                        param_, job_tree)

            # For each subtree (of type "[-> sth]" or "[sth1 -> sth2]")
            for job_subtree in job_tree[3]:

                # We update the dependencies: if the id is in the list
                # (and if the command exists), we add
                # the job id in the dependencies
                if(is_selected and command is not None):
                    child_before_dependency = run_before_dependency+[run_name]
                else:
                    child_before_dependency = run_before_dependency

                # We run recursively the subtree (and we get the dependency)
                subtree_after_dependency = self._run(
                    job_subtree, job_subtree[2], param_,
                    var_, child_before_dependency, child_tree_id)

                # We add the new dependencies in the set
                section_after_dependency.update(subtree_after_dependency)

            # We add our current run in the after dependency if the job
            # id is in the list (and if the command exists)
            if(is_selected and command is not None):
                section_after_dependency.add(run_name)

            # If we are in sequential mode, then, we need to update
            # the before dependency of the section, to run sequentially
            if(job_tree[5] is True):
                section_before_dependency = get_sorted_run_name_list(
                    section_after_dependency)

        # We keep this list before the loop: a "|->" subtree must not wait for
        # the other ones
        sorted_section_after_dependency = get_sorted_run_name_list(
            section_after_dependency)

        # For each subtree (of type "[sth1 |-> sth2]")
        for job_subtree in job_tree[4]:

            # We run recursively the subtree (and we get the dependency)
            subtree_after_dependency = self._run(
                job_subtree, job_subtree[2],
                known_param, known_var, sorted_section_after_dependency,
                known_tree_id)
            # We add the new dependencies in the set
            section_after_dependency.update(subtree_after_dependency)

        # We return the dependencies of the node
        return get_sorted_run_name_list(section_after_dependency)

    def _run_command(self, command, run_name=None, job_list=None,
                     param=None, job_tree=None):
        # To be implemented!
        raise NotImplementedError


###############################################################################

class PrintLaunchConfig(LaunchConfig):

    def _run_command(self, command, run_name=None, dependency=None,
                     param=None, job_tree=None):
        # We create the message (with the run_id instead of the run name,
        # and with the compressed dependencies, e.g., "1:3,6")
        run_id = int(run_name.split("_")[-1])
        dependency_id_list = [int(name.split("_")[-1]) for name in dependency]
        msg = "Job: {}".format(run_id)
        msg += " - Dependency: {}".format(get_job_string(dependency_id_list))

        # We print the message
        logging.info(msg+"\n")
        logging.info("-"*len(msg)+"\n")

        # We print the command
        logging.info(command+"\n")


###############################################################################

class LocalLaunchConfig(LaunchConfig):

    def _run_command(self, command, run_name=None, job_list=None,
                     param=None, job_tree=None):
        # We execute the command in the shell
        subprocess.call(command, shell=True)


###############################################################################

class ClusterLaunchConfig(LaunchConfig):

    def __init__(self, f, job_id_list, config, queue, sleep):
        super().__init__(f, job_id_list)
        self.config = config
        self.queue = queue
        self.sleep = sleep
        self.__job_id_dict = {}
        self.__todo_list = []

    def get_job_id(self, run_name):
        # We get the id of a job in the dict given the job name
        try:
            return self.__job_id_dict[run_name]
        except KeyError:
            return None

    def set_job_id(self, run_name, job_id):
        # We save the id of a job in the dict given the job name
        self.__job_id_dict[run_name] = job_id

    def run(self):
        # We run the jobs (i.e., we execute run_command for each job)
        super().run()
        # and we submit them progressively
        if(self.queue is not None):
            self.__submit_todo_list()

    def _run_command(self, command, run_name=None, job_list=None,
                     param=None, job_tree=None):
        # If the queue is not limited, we directly submit the job
        if(self.queue is None):
            self._submit(command, run_name, job_list)
        # Otherwise, we save it to submit it later
        else:
            self.__todo_list.append((command, run_name, job_list))

    def __submit_todo_list(self):
        # We keep the name of the jobs that have been submitted
        submitted_set = set()

        # While there are some jobs to submit,
        while(len(self.__todo_list) > 0):

            # We get the jobs in the queue and the ones that are finished
            queue_set = set(self._get_queue_name_list())
            finished_set = submitted_set - queue_set
            queue_size = len(queue_set)

            # For each job (ordered by run_id),
            new_todo_list = []
            for command, run_name, job_list in self.__todo_list:
                # We keep the job if the queue is full or if some of the
                # jobs it depends on are not finished
                if(queue_size >= self.queue
                   or not(set(job_list) <= finished_set)):
                    new_todo_list.append((command, run_name, job_list))
                    continue

                # Otherwise, we submit the job
                if(self._submit(command, run_name, [])):
                    # and add the job in the submitted set if the
                    # submission was successful
                    submitted_set.add(run_name)
                    queue_size += 1
                else:
                    # otherwise we add it again in the todo list
                    new_todo_list.append((command, run_name, job_list))

            self.__todo_list = new_todo_list

            # We wait before rechecking the queue
            if(len(self.__todo_list) > 0):
                time.sleep(self.sleep)

    def _get_queue_name_list(self):
        # To be implemented!
        raise NotImplementedError

    def _submit(self, command, run_name, job_list):
        # To be implemented!
        raise NotImplementedError


###############################################################################

class SlurmLaunchConfig(ClusterLaunchConfig):

    def _get_queue_name_list(self):
        # We get the name of the jobs in the queue (without the header and
        # with a large width, otherwise the names are truncated)
        result = subprocess.run("squeue -h -u $(whoami) -o %.100j",
            shell=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, universal_newlines=True
        )
        # and we only keep the jobs launched by this run
        name_list = [name.strip() for name in result.stdout.split("\n")]
        return [
            name for name in name_list
            if name.startswith(self.prefix_run_name)]

    def _submit(self, command, run_name, job_list):

        # We get all the job id on which our job depends
        new_job_list = []
        if(job_list is not None):
            for run_name_ in job_list:
                job_id = self.get_job_id(run_name_)
                if(job_id is not None):
                    new_job_list.append(job_id)
        job_list = new_job_list

        # We create the option for the dependencies
        if(len(job_list) > 0):
            dependency = "--dependency=afterany:"
        else:
            dependency = ""
        for job_id in job_list:
            if(job_id is not None):
                dependency += str(job_id)+":"
        dependency = dependency[:-1]

        # We get the default configuration file
        config_file_list = glob.glob("./run_slurm_default*")
        if(len(config_file_list) == 0):
            raise RuntimeError(
                "There is no default configuration file for slurm")
        if(len(config_file_list) > 1):
            raise RuntimeError(
                "There is more than one default configuration file for slurm")
        config_file = config_file_list[0]

        # We get the right configuration file
        if(self.config is not None):
            config_file = None
            config_file_list = glob.glob("./run_slurm*")
            for config_file_ in config_file_list:
                if(config_file_ == f"./run_slurm_{self.config}".format()
                   or (config_file_ == f"./run_slurm_default_{self.config}")):
                    config_file = config_file_
                    continue
            if(config_file is None):
                raise RuntimeError(
                    "There is no configuration file"
                    + f"named {self.config} for slurm")

        # We run the command to run oar
        result = subprocess.run("sbatch {} -J {} {} '{}'".format(
            dependency, run_name, config_file, command),
            shell=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, universal_newlines=True
        )
        logging.info("Executing sbatch {} -J {} {} '{}'\n".format(
            dependency, run_name, config_file, command)
        )
        print(result.stdout, end="")
        print(result.stderr, end="")

        # We get the job id and save it
        re_match = re.search(r'\d+', result.stdout)
        if(re_match):
            job_id = re_match.group(0)
            self.set_job_id(run_name, int(job_id))

        # We return if the submission succeeded
        return re_match is not None

###############################################################################

class OarLaunchConfig(ClusterLaunchConfig):

    def _get_queue_name_list(self):
        # We get the jobs in the queue (in json to have their names)
        result = subprocess.run("oarstat -J -u $(whoami)",
            shell=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, universal_newlines=True
        )
        job_dict = {}
        if(result.stdout.strip() != ""):
            job_dict = json.loads(result.stdout)
        # and we only keep the jobs launched by this run
        name_list = [str(job.get("name")) for job in job_dict.values()]
        return [
            name for name in name_list
            if name.startswith(self.prefix_run_name)]

    def _submit(self, command, run_name, job_list):

        # We get all the job id on which our job depends
        new_job_list = []
        if(job_list is not None):
            for run_name_ in job_list:
                job_id = self.get_job_id(run_name_)
                if(job_id is not None):
                    new_job_list.append(job_id)
        job_list = new_job_list

        # We create the options for the dependencies
        dependency = ""
        for job_id in job_list:
            if(job_id is not None):
                dependency += "-a {} ".format(job_id)
        dependency = dependency[:-1]

        # We get the default configuration file
        config_file_list = glob.glob("./run_oar_default*")
        if(len(config_file_list) == 0):
            raise RuntimeError(
                "There is no default configuration file for oar")
        if(len(config_file_list) > 1):
            raise RuntimeError(
                "There is more than one default configuration file for oar")
        config_file = config_file_list[0]

        # We get the right configuration file
        if(self.config is not None):
            config_file = None
            config_file_list = glob.glob("./run_oar*")
            for config_file_ in config_file_list:
                if(config_file_ == f"./run_oar_{self.config}".format()
                   or (config_file_ == f"./run_oar_default_{self.config}")):
                    config_file = config_file_
                    continue
            if(config_file is None):
                raise RuntimeError(
                    "There is no configuration file"
                    + f"named {self.config} for oar")

        # We run the command to run oar
        result = subprocess.run("oarsub {} -n {} -S '{} {}'".format(
            dependency, run_name, config_file, command),
            shell=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, universal_newlines=True
        )
        logging.info("Executing oarsub {} -n {} -S '{} {}'\n".format(
            dependency, run_name, config_file, command)
        )
        print(result.stdout, end="")
        print(result.stderr, end="")

        # We get the job id and save it
        re_match = re.search(r'OAR_JOB_ID=(\d+)', result.stdout)
        if(re_match):
            job_id = re_match.group(1)
            self.set_job_id(run_name, int(job_id))

        # We return if the submission succeeded
        return re_match is not None

###############################################################################

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)
    logging.StreamHandler.terminator = ""

    # ----------------------------------------------------------------------- #

    arg_parser = argparse.ArgumentParser(
        description='Execute the job described in the ini file')

    arg_parser.add_argument(
        "mode", metavar="mode", type=str,
        help="The mode of execution (either print, local, slurm, or oar)")
    arg_parser.add_argument(
        "path", metavar="path", type=str,
        help="The path of the ini file")
    arg_parser.add_argument(
        "--config", metavar="config", default=None, type=str,
        help="The configuration associated with the mode slurm or oar")
    arg_parser.add_argument(
        "--job", metavar="job", default=None, type=str,
        help="The job's id or the job_id_list of the jobs to execute")
    arg_parser.add_argument(
        "--queue", metavar="queue", default=None, type=int,
        help="The maximum number of jobs in the queue"
    )
    arg_parser.add_argument(
        "--sleep", metavar="sleep", default=None, type=int,
        help="The time (sec) before rechecking the number of jobs in the queue"
    )

    arg_list = arg_parser.parse_args()
    mode = arg_list.mode
    path = arg_list.path
    config = arg_list.config
    job = arg_list.job
    queue = arg_list.queue
    sleep = arg_list.sleep

    # We create the list of job id to execute
    job_id_list = None
    # If the option --job has been selected
    if(job is not None):

        # We create the list
        job_id_list = []

        # For each id range/id
        job_range_list = job.split(",")
        for job_range in job_range_list:

            # If it is a tree_id, we add it in the list
            if(job_range.startswith("-")):
                if(":" in job_range):
                    arg_parser.error(
                        "--job: a tree_id cannot be in a range")
                tree_id = job_range[1:].split("-")
                # (if it ends with "-", it selects the jobs below it)
                is_below = (tree_id[-1] == "")
                if(is_below):
                    tree_id.pop()
                try:
                    tree_id = tuple([int(r) for r in tree_id])
                except ValueError:
                    arg_parser.error("--job: these are not valid job ids")
                if(len(tree_id) == 0):
                    arg_parser.error("--job: these are not valid job ids")
                if(is_below):
                    tree_id = tree_id+("-",)
                job_id_list.append(tree_id)

            # Otherwise, it is a run_id (or a range of run_id)
            else:
                # We get the ids in the "range"
                try:
                    job_range = job_range.split(":")
                    job_range = sorted([int(r) for r in job_range])
                except ValueError:
                    arg_parser.error("--job: these are not valid job ids")

                if(len(job_range) > 2):
                    arg_parser.error(
                        "--job: a range must contain 2 values only")

                # We add all the ids in the list
                if(len(job_range) == 2):
                    job_range = list(range(job_range[0], job_range[1]+1))
                job_id_list = job_id_list+job_range

    if(mode != "print" and mode != "local"
       and mode != "slurm" and mode != "oar"
       ):
        arg_parser.error("mode: it must be either print, local, slurm or oar")
    if(not(os.path.exists(path))):
        arg_parser.error("path: {} does not exist".format(path))

    if(config is not None and (mode == "print" or mode == "local")):
        arg_parser.error("--config: it is only available for slurm or oar")
    if(queue is not None and (mode == "print" or mode == "local")):
        arg_parser.error("--queue: it is only available for slurm or oar")
    if(sleep is not None and (mode == "print" or mode == "local")):
        arg_parser.error("--sleep: it is only available for slurm or oar")
    if(sleep is None and (mode != "print" and mode != "local")):
        sleep = 60

    # ----------------------------------------------------------------------- #

    if(mode == "print"):
        PrintLaunchConfig(path, job_id_list).run()
    elif(mode == "local"):
        LocalLaunchConfig(path, job_id_list).run()
    elif(mode == "slurm"):
        SlurmLaunchConfig(path, job_id_list, config, queue, sleep).run()
    elif(mode == "oar"):
        OarLaunchConfig(path, job_id_list, config, queue, sleep).run()